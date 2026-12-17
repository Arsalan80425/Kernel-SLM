import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for element-wise multiplication
source = """
#include <torch/extension.h>

__global__ void multiply_scalar_kernel(const float* A, float* C, float s, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        C[idx] = A[idx] * s;
    }
}

torch::Tensor multiply_scalar_cuda(torch::Tensor A, float s) {
    auto C = torch::empty_like(A);
    int num_elements = A.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    multiply_scalar_kernel<<<grid_size, block_size>>>(A.data_ptr<float>(), C.data_ptr<float>(), s, num_elements);
    return C;
}
"""

cpp_src = """
torch::Tensor multiply_scalar_cuda(torch::Tensor A, float s);
"""

# Compile and load the CUDA extension
multiply_extension = load_inline(
    name='multiply_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['multiply_scalar_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, s: float) -> torch.Tensor:
        return multiply_extension.multiply_scalar_cuda(A, s)