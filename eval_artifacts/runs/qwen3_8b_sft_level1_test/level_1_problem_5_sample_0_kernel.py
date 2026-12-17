import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused matrix-scalar multiplication
source = """
#include <torch/extension.h>

__global__ void scalar_mul_kernel(const float* A, float s, float* C, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        C[idx] = A[idx] * s;
    }
}

torch::Tensor scalar_mul_cuda(torch::Tensor A, float s) {
    auto C = torch::empty_like(A);
    const int num_elements = A.numel();
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;
    scalar_mul_kernel<<<grid_size, block_size>>>(A.data_ptr<float>(), s, C.data_ptr<float>(), num_elements);
    return C;
}
"""

cpp_src = """
torch::Tensor scalar_mul_cuda(torch::Tensor A, float s);
"""

# Load the CUDA extension
scalar_mul_extension = load_inline(
    name='scalar_mul_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['scalar_mul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, s: float) -> torch.Tensor:
        return scalar_mul_extension.scalar_mul_cuda(A, s)