import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused GEMM, max, mean subtraction, and GELU
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, mask));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_max(float val) {
    __shared__ float shm[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_max(val);

    if (lane == 0) {
        shm[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shm[lane] : -INFINITY;
    if (wid == 0) {
        val = warp_reduce_max(val);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    __shared__ float shm[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_sum(val);

    if (lane == 0) {
        shm[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shm[lane] : 0.0f;
    if (wid == 0) {
        val = warp_reduce_sum(val);
    }
    return val;
}

__global__ void fused_gemm_max_mean_gelu_kernel(const float* A, const float* B, float* C, int M, int K, int N, int max_dim, float alpha) {
    int batch = blockIdx.x;
    int tid = threadIdx.x;
    int col = tid;

    // GEMM: C += alpha * A * B
    float c_val = 0.0f;
    for (int k = tid; k < K; k += blockDim.x) {
        float a_val = A[k * M + batch];
        float b_val = B[k * N + col];
        c_val += a_val * b_val * alpha;
    }
    C[batch * N + col] = c_val;

    // Max operation along specified dimension
    float max_val = -INFINITY;
    for (int i = tid; i < N; i += blockDim.x) {
        max_val = fmaxf(max_val, C[batch * N + i]);
    }
    max_val = block_reduce_max(max_val);

    // Mean subtraction and GELU
    float sum = 0.0f;
    for (int i = tid; i < N; i += blockDim.x) {
        sum += (C[batch * N + i] - max_val) * (C[batch * N + i] - max_val);
    }
    float mean = sqrtf(block_reduce_sum(sum) / N);

    for (int i = tid; i < N; i += blockDim.x) {
        float x = C[batch * N + i] - max_val;
        float gelu = x * 0.5f * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
        C[batch * N + i] = gelu / (mean + 1e-8);
    }
}

torch::Tensor fused_gemm_max_mean_gelu_cuda(torch::Tensor A, torch::Tensor B, int M, int K, int N, int max_dim, float alpha) {
    auto C = torch::empty({A.size(0), N}, A.options());
    int block_size = 256;
    int grid_size = A.size(0);
    
    fused_gemm_max_mean_gelu_kernel<<<grid_size, block_size>>>(
        A.contiguous().data_ptr<float>(),
        B.contiguous().data_ptr<float>(),
        C.data_ptr<float>(),
        M, K, N, max_dim, alpha
    );
    
    return C;
}
"""

cpp_src = """
torch::Tensor fused_gemm_max_mean_gelu_cuda(torch::Tensor A, torch::Tensor B, int M, int K, int N, int max_dim, float alpha);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_max_mean_gelu_kernel'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, max_dim):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.max_dim = max_dim

    def forward(self, x):
        A = self.gemm.weight
        B = self.gemm.bias
        M = x.size(1)
        K = A.size(0)
        N = B.size(0)
        alpha = 1.0f
        
        return fused_ops.fused_gemm_max_mean_gelu_cuda(A, B, M, K, N, self.max_dim, alpha)