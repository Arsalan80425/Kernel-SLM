import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused matrix multiplication CUDA kernel
source = """
#include <torch/extension.h>

__global__ void matrix_mult_kernel(const float* A, const float* B, float* C, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (row >= N || col >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < N; ++k) {
        sum += A[row * N + k] * B[k * N + col];
    }
    C[row * N + col] = sum;
}

torch::Tensor matrix_mult_cuda(torch::Tensor A, torch::Tensor B) {
    int N = A.size(0);
    auto C = torch::empty_like(A);
    
    dim3 grid((N + 31) / 32, (N + 31) / 32);
    dim3 block(32, 32);
    
    matrix_mult_kernel<<<grid, block>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), N);
    return C;
}
"""

cpp_src = """
torch::Tensor matrix_mult_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
matrix_mult = load_inline(
    name='matrix_mult',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['matrix_mult_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return matrix_mult.matrix_mult_cuda(A, B)