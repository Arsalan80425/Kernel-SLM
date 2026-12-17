import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM, multiplication, and LeakyReLU
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void gemm_mul_leaky_relu_kernel(
    const float* A, const float* B, float* C, float multiplier, float negative_slope,
    int M, int K, int N) {
    
    extern __shared__ float sdata[];
    int row = blockIdx.x;
    int col = threadIdx.x;
    
    if (row >= M || col >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        int A_idx = row * K + k;
        int B_idx = k * N + col;
        float a = A[A_idx];
        float b = B[B_idx];
        sum += a * b;
    }

    sdata[col] = sum;
    __syncthreads();

    float max_val = -INFINITY;
    for (int k = 0; k < K; ++k) {
        max_val = fmaxf(max_val, sdata[k]);
    }

    float sum_abs = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum_abs += fabsf(sdata[k]);
    }
    float mean = sum_abs / K;
    sum_abs = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum_abs += fabsf(sdata[k] - mean);
    }
    float std = sqrtf(sum_abs / K);

    float normalized = (sdata[col] - mean) / std;
    float val = normalized * multiplier;
    C[row * N + col] = val > 0 ? val : val * negative_slope;
}

torch::Tensor gemm_mul_leaky_relu_cuda(
    torch::Tensor A, torch::Tensor B, float multiplier, float negative_slope) {
    
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    auto C = torch::empty({M, N}, A.options());
    int block_size = 256;
    dim3 grid(M);
    dim3 block(block_size);
    size_t shared_mem = N * sizeof(float);

    gemm_mul_leaky_relu_kernel<<<grid, block, shared_mem>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(),
        multiplier, negative_slope, M, K, N
    );

    return C;
}
"""

cpp_src = """
torch::Tensor gemm_mul_leaky_relu_cuda(torch::Tensor A, torch::Tensor B, float multiplier, float negative_slope);
"""

# Load the CUDA extension
gemm_ext = load_inline(
    name='gemm_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gemm_mul_leaky_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, multiplier, negative_slope):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.multiplier = multiplier
        self.leaky_relu = nn.LeakyReLU(negative_slope)

    def forward(self, x):
        return gemm_ext.gemm_mul_leaky_relu_cuda(
            self.gemm.weight, self.gemm.bias, self.multiplier, self.leaky_relu.negative_slope
        )