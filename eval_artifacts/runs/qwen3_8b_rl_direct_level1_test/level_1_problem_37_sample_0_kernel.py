import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for Frobenius norm normalization
source = """
#include <torch/extension.h>

__global__ void frobenius_norm_kernel(const float* input, float* output, float norm, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        output[idx] = input[idx] / norm;
    }
}

torch::Tensor frobenius_norm_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    float norm = torch::norm(input, p='fro').item<float>();
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    frobenius_norm_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), norm, num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor frobenius_norm_cuda(torch::Tensor input);
"""

# Load the CUDA extension
frobenius_norm_extension = load_inline(
    name='frobenius_norm_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['frobenius_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return frobenius_norm_extension.frobenius_norm_cuda(x)