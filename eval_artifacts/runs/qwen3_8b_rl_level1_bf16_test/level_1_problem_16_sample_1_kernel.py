import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused transpose+GEMM
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_gemm_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[k * M + row] * B[k * N];
    }
    C[row * N] = sum;
}

torch::Tensor fused_gemm_cuda(torch::Tensor A, torch::Tensor B) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);
    
    auto C = torch::empty({M, N}, A.options());
    
    const int block_size = 256;
    int grid_size = (M + block_size - 1) / block_size;
    
    fused_gemm_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        M, K, N
    );
    
    return C;
}
"""

cpp_src = """
torch::Tensor fused_gemm_cuda(torch::Tensor A, torch::Tensor B);
"""

# Compile and load the CUDA extension
fused_gemm = load_inline(
    name='fused_gemm',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return fused_gemm.fused_gemm_cuda(A, B)