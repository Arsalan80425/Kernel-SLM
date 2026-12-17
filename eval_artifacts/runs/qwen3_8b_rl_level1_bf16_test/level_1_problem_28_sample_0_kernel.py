import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused hardsigmoid CUDA kernel
source = """
#include <torch/extension.h>

__global__ void hardsigmoid_kernel(const float* input, float* output, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        float out = fmaxf(0.0f, fminf(x + 3.0f, 6.0f) * 0.16666667f);
        output[idx] = out;
    }
}

torch::Tensor hardsigmoid_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;
    hardsigmoid_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor hardsigmoid_cuda(torch::Tensor input);
"""

# Compile and load the CUDA extension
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