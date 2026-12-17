import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused scalar multiplication
source = """
#include <torch/extension.h>

__global__ void scalar_mul_kernel(const float* A, float* C, float s, int total_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elements) {
        C[idx] = A[idx] * s;
    }
}

torch::Tensor scalar_mul_cuda(torch::Tensor A, float s) {
    auto C = torch::empty_like(A);
    const int total_elements = A.numel();
    const int block_size = 256;
    const int grid_size = (total_elements + block_size - 1) / block_size;
    scalar_mul_kernel<<<grid_size, block_size>>>(A.data_ptr<float>(), C.data_ptr<float>(), s, total_elements);
    return C;
}
"""

cpp_src = """
torch::Tensor scalar_mul_cuda(torch::Tensor A, float s);
"""

# Compile and load the CUDA extension
scalar_mul_extension = load_inline(
    name='scalar_mul_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['scalar_mul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, A: torch.Tensor, s: float) -> torch.Tensor:
        return scalar_mul_extension.scalar_mul_cuda(A, s)