import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for Frobenius norm normalization
source = """
#include <torch/extension.h>

__global__ void frobenius_norm_kernel(const float* input, float* output, float norm_val, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        output[idx] = input[idx] / norm_val;
    }
}

torch::Tensor frobenius_norm_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    float norm_val = torch::norm(input, 'fro').item<float>();
    
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    frobenius_norm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        norm_val,
        num_elements
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor frobenius_norm_cuda(torch::Tensor input);
"""

# Load the CUDA extension
frobenius_norm = load_inline(
    name='frobenius_norm',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['frobenius_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return frobenius_norm.frobenius_norm_cuda(x)