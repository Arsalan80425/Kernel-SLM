import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused GEMM, max, mean subtraction, and GELU
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_gemm_max_mean_sub_gelu_kernel(
    const float* A, const float* B, float* C, float* mean,
    int M, int K, int N, float alpha, float beta, float scale, float shift) {
    
    extern __shared__ float shared[];
    
    // Compute GEMM (C = alpha * A * B + beta * C)
    int row = blockIdx.x;
    int col = threadIdx.x;
    int elements_per_thread = (N + blockDim.x - 1) / blockDim.x;
    float sum = 0.0f;
    float max_val = -INFINITY;

    for (int i = col; i < N; i += blockDim.x) {
        for (int j = 0; j < elements_per_thread; ++j) {
            int idx = i * K + threadIdx.y * K + j;
            if (idx < K) {
                float val = A[row * K + idx] * B[idx * N + col];
                sum += val;
                max_val = fmaxf(max_val, val);
            }
        }
    }

    shared[threadIdx.y * blockDim.x + threadIdx.x] = sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shared[threadIdx.y * blockDim.x + threadIdx.x] += 
                shared[threadIdx.y * blockDim.x + threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        mean[row] = shared[0] / N;
    }

    __syncthreads();

    if (row < M) {
        for (int i = col; i < N; i += blockDim.x) {
            for (int j = 0; j < elements_per_thread; ++j) {
                int idx = i * K + threadIdx.y * K + j;
                if (idx < K) {
                    float val = A[row * K + idx] * B[idx * N + col];
                    val = (val - mean[row]) * scale + shift;
                    val = 0.5f * val * (1.0f + tanhf(val * 0.5f * M_PI));
                    C[row * N + i] = val;
                }
            }
        }
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor A, torch::Tensor B, float alpha, float beta, float scale, float shift) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);
    torch::Tensor C = torch::empty({M, N}, A.options());
    torch::Tensor mean = torch::empty(M, A.options());

    int block_size = 256;
    dim3 grid(M);
    dim3 block(block_size);

    size_t shared_mem_size = block_size * sizeof(float);
    fused_gemm_max_mean_sub_gelu_kernel<<<grid, block, shared_mem_size>>>(
        A.contiguous().data_ptr<float>(),
        B.contiguous().data_ptr<float>(),
        C.data_ptr<float>(),
        mean.data_ptr<float>(),
        M, K, N,
        alpha, beta, scale, shift
    );

    return C;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor A, torch::Tensor B, float alpha, float beta, float scale, float shift);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, max_dim):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.max_dim = max_dim

    def forward(self, x):
        alpha = 1.0
        beta = 0.0
        scale = 1.0
        shift = 0.0
        return fused_ops.fused_ops_cuda(
            self.gemm.weight, self.gemm.bias, alpha, beta, scale, shift
        )