import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused matrix-scalar multiplication
source = """
#include <torch/extension.h>

__global__ void matrix_scalar_mul_kernel(const float* A, float* C, float s, int M, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < M && col < N) {
        C[row * N + col] = A[row * N + col] * s;
    }
}

torch::Tensor matrix_scalar_mul_cuda(torch::Tensor A, float s) {
    auto C = torch::empty_like(A);
    int M = A.size(0);
    int N = A.size(1);

    const int block_size = 16;
    dim3 grid((M + block_size - 1) / block_size, (N + block_size - 1) / block_size);
    dim3 block(block_size, block_size);

    matrix_scalar_mul_kernel<<<grid, block>>>(A.data_ptr<float>(), C.data_ptr<float>(), s, M, N);

    return C;
}
"""

cpp_src = """
torch::Tensor matrix_scalar_mul_cuda(torch::Tensor A, float s);
"""

# Load the CUDA extension
matrix_scalar_mul = load_inline(
    name='matrix_scalar_mul',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['matrix_scalar_mul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, s: float) -> torch.Tensor:
        return matrix_scalar_mul.matrix_scalar_mul_cuda(A, s)