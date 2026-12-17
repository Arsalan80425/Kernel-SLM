import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused CUDA kernel for linear + sigmoid + linear + logsumexp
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
    const float* A, const float* B, const float* C, const float* D,
    float* output, int M, int K, int N, int K2
) {
    extern __shared__ float sdata[];

    int row = blockIdx.x;
    if (row >= M) return;

    // Load B^T into shared memory
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        sdata[i] = B[i * K2 + threadIdx.y];
    }
    __syncthreads();

    // GEMM: C = A * B^T
    float c_val = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        c_val += A[row * K + i] * sdata[i];
    }
    c_val = block_reduce_sum(c_val);
    c_val = c_val / K;

    // Apply sigmoid
    float sigmoid_val = 1.0f / (1.0f + expf(-c_val));

    // Load D into shared memory
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        sdata[i] = D[i * K2 + threadIdx.y];
    }
    __syncthreads();

    // GEMM: output = sigmoid_val * D
    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        max_val = fmaxf(max_val, sdata[i]);
    }
    max_val = block_reduce_max(max_val);

    float sum = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        sum += expf(sigmoid_val * sdata[i] - max_val);
    }
    sum = block_reduce_sum(sum);

    output[row] = max_val + logf(sum / K2);
}

torch::Tensor fused_gemm_sigmoid_gemm_logsumexp_cuda(
    torch::Tensor A, torch::Tensor B, torch::Tensor C, torch::Tensor D
) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);
    int K2 = D.size(1);

    auto output = torch::empty({M}, A.options());

    dim3 grid(M);
    dim3 block(256, 32);
    size_t shared_mem = 256 * sizeof(float);

    fused_gemm_sigmoid_gemm_logsumexp_kernel<<<grid, block, shared_mem>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        D.data_ptr<float>(),
        output.data_ptr<float>(),
        M, K, N, K2
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_sigmoid_gemm_logsumexp_cuda(
    torch::Tensor A, torch::Tensor B, torch::Tensor C, torch::Tensor D
);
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
        return fused_ops.fused_gemm_sigmoid_gemm_logsumexp_cuda(
            self.linear1.weight, self.linear1.bias,
            self.linear2.weight, self.linear2.bias
        )