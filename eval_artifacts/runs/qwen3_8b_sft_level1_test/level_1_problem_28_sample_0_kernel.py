import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused hardsigmoid activation
source = """
#include <torch/extension.h>

__global__ void hardsigmoid_kernel(const float* input, float* output, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        float scaled = x * (1.0f / 6.0f);
        float clamped = fmaxf(0.0f, fminf(scaled + 3.0f/6.0f, 1.0f));
        output[idx] = clamped;
    }
}

torch::Tensor hardsigmoid_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    const int num_elements = input.numel();
    const int block_size = 256;
    const int num_blocks = (num_elements + block_size - 1) / block_size;
    hardsigmoid_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements
    );
    return output;
}
"""

cpp_src = """
torch::Tensor hardsigmoid_cuda(torch::Tensor input);
"""

# Load the CUDA extension
hardsigmoid_ext = load_inline(
    name='hardsigmoid_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['hardsigmoid_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return hardsigmoid_ext.hardsigmoid_cuda(x)