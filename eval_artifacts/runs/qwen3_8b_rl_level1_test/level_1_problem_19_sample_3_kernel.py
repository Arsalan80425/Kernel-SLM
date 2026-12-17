import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused ReLU CUDA kernel
source = """
#include <torch/extension.h>

__global__ void fused_relu_kernel(const float* input, float* output, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        output[idx] = fmaxf(input[idx], 0.0f);
    }
}

torch::Tensor fused_relu_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;
    fused_relu_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor fused_relu_cuda(torch::Tensor input);
"""

# Compile and load CUDA extension
fused_relu = load_inline(
    name='fused_relu',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_relu.fused_relu_cuda(x)