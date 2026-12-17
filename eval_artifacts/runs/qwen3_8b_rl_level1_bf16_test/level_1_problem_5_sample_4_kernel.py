import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused scalar multiplication
source = """
#include <torch/extension.h>

__global__ void scalar_mul_kernel(const float *A, float *C, float s, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        C[idx] = A[idx] * s;
    }
}

torch::Tensor scalar_mul_cuda(torch::Tensor A, float s) {
    torch::Tensor C = torch::empty_like(A);
    int64_t size = A.numel();
    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    scalar_mul_kernel<<<num_blocks, block_size>>>(A.data_ptr<float>(), C.data_ptr<float>(), s, size);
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
        super().__init__()

    def forward(self, A: torch.Tensor, s: float) -> torch.Tensor:
        return scalar_mul_extension.scalar_mul_cuda(A, s)