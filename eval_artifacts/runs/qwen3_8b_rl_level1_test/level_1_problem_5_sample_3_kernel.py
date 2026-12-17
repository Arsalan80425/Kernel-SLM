import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for element-wise scalar multiplication
source = """
#include <torch/extension.h>

__global__ void multiply_scalar_kernel(const float* A, float* C, float s, int M, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = M * N;
    if (idx < total_elements) {
        int row = idx / N;
        int col = idx % N;
        C[row * N + col] = A[row * N + col] * s;
    }
}

torch::Tensor multiply_scalar_cuda(torch::Tensor A, float s) {
    auto C = torch::empty_like(A);
    int M = A.size(0);
    int N = A.size(1);
    int total_elements = M * N;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    multiply_scalar_kernel<<<grid_size, block_size>>>(A.data_ptr<float>(), C.data_ptr<float>(), s, M, N);
    return C;
}
"""

cpp_src = """
torch::Tensor multiply_scalar_cuda(torch::Tensor A, float s);
"""

# Compile and load the CUDA extension
multiply_scalar = load_inline(
    name='multiply_scalar',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['multiply_scalar_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, s: float) -> torch.Tensor:
        return multiply_scalar.multiply_scalar_cuda(A, s)