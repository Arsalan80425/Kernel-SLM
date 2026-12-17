import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for fused GEMM+sigmoid and LogSumExp
source = """
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cublasLt.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_sum(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < (blockDim.x + WARP_SIZE - 1) / WARP_SIZE) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void fused_gemm_sigmoid_kernel(const float* A, const float* B, float* C, int M, int K, int N, float beta) {
    extern __shared__ float smem[];
    int row = blockIdx.x;
    if (row >= M) return;

    const float* A_col = A + row * K;
    float* C_row = C + row * N;

    // Load A and B into shared memory
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        smem[i] = A_col[i];
    }
    __syncthreads();

    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        smem[K + j] = B[j * K];
    }
    __syncthreads();

    // Compute matrix multiplication
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        float sum = 0.0f;
        for (int k = 0; k < i; k++) {
            sum += smem[k] * smem[K + k];
        }
        smem[K + i] = sum;
    }
    __syncthreads();

    // Apply sigmoid
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        smem[K + i] = 1.0f / (1.0f + expf(-smem[K + i]));
    }

    // Write output
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        C_row[j] = smem[K + j];
    }
}

torch::Tensor fused_gemm_sigmoid_cuda(torch::Tensor A, torch::Tensor B, float beta) {
    int M = A.size(0), K = A.size(1), N = B.size(0);
    torch::Tensor C = torch::empty({M, N}, A.options());
    int block_size = 256;
    dim3 grid(M);
    fused_gemm_sigmoid_kernel<<<grid, block_size, K * N * sizeof(float)>>>(
        A.contiguous().data_ptr<float>(),
        B.contiguous().data_ptr<float>(),
        C.data_ptr<float>(),
        M, K, N, beta
    );
    return C;
}

__global__ void logsumexp_kernel(const float* x, float* out, int D) {
    extern __shared__ float smem[];
    int tid = threadIdx.x;
    smem[tid] = (tid < D) ? x[tid] : -INFINITY;
    __syncthreads();

    for (int s = 1; s < D; s *= 2) {
        smem[tid] += __ldg(smem + tid + s);
    }
    __syncthreads();

    if (tid == 0) {
        smem[0] = logf(smem[0]);
    }
    __syncthreads();

    out[0] = smem[0];
}

torch::Tensor logsumexp_cuda(torch::Tensor x) {
    int D = x.size(1);
    torch::Tensor out = torch::empty({x.size(0)}, x.options());
    int block_size = 32;
    logsumexp_kernel<<<x.size(0), block_size, D * sizeof(float)>>>(
        x.contiguous().data_ptr<float>(),
        out.data_ptr<float>(),
        D
    );
    return out;
}
"""

cpp_src = """
torch::Tensor fused_gemm_sigmoid_cuda(torch::Tensor A, torch::Tensor B, float beta);
torch::Tensor logsumexp_cuda(torch::Tensor x);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_sigmoid_cuda', 'logsumexp_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = fused_ops.fused_gemm_sigmoid_cuda(self.linear1.weight, x, 1.0)
        x = fused_ops.logsumexp_cuda(x)
        return x