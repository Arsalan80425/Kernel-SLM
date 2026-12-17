import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused CUDA kernel for linear, sigmoid, and logsumexp
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, mask));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_max(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_max(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = warp_reduce_max((lane_id < num_warps) ? shm[lane_id] : -INFINITY);
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_sum(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = warp_reduce_sum((lane_id < num_warps) ? shm[lane_id] : 0.0f);
    return v;
}

__global__ void fused_gemm_sigmoid_gemm_logsumexp_kernel(
    const float* A, const float* B, const float* bias,
    float* output, int M, int K, int N
) {
    extern __shared__ float sdata[];

    int row = blockIdx.x;
    int tid = threadIdx.x;

    // Load A^T (K x M) into shared memory
    for (int i = tid; i < K; i += blockDim.x) {
        sdata[i * M + row] = A[i * M + row];
    }
    __syncthreads();

    // Perform GEMM: C = A^T * B + bias
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        float val = sdata[k * M + row] * B[k * N + tid];
        sum += val;
    }
    sum += bias[tid];
    output[row * N + tid] = sum;

    // Apply sigmoid
    output[row * N + tid] = 1.0f / (1.0f + expf(-output[row * N + tid]));

    // Compute max and sum for logsumexp
    float max_val = -INFINITY;
    for (int i = tid; i < N; i += blockDim.x) {
        max_val = fmaxf(max_val, output[row * N + i]);
    }
    max_val = block_reduce_max(max_val);

    float sum_exp = 0.0f;
    for (int i = tid; i < N; i += blockDim.x) {
        sum_exp += expf(output[row * N + i] - max_val);
    }
    sum_exp = block_reduce_sum(sum_exp);

    output[row * N + tid] = max_val + logf(sum_exp);
}

torch::Tensor fused_gemm_sigmoid_gemm_logsumexp_cuda(
    torch::Tensor A, torch::Tensor B, torch::Tensor bias, int M, int K, int N
) {
    auto output = torch::empty({M, N}, A.options());
    int block_size = 256;
    int grid_size = M;
    size_t shared_mem_size = K * M * sizeof(float);
    fused_gemm_sigmoid_gemm_logsumexp_kernel<<<grid_size, block_size, shared_mem_size>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), bias.data_ptr<float>(),
        output.data_ptr<float>(), M, K, N
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_sigmoid_gemm_logsumexp_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias, int M, int K, int N);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_sigmoid_gemm_logsumexp_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        A = self.linear1.weight
        B = self.linear2.weight
        bias = self.linear2.bias
        M = x.size(0)
        K = self.linear1.out_features
        N = self.linear2.out_features
        return fused_ops.fused_gemm_sigmoid_gemm_logsumexp_cuda(A, B, bias, M, K, N)