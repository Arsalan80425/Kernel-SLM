import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused HardSwish + ReLU activation
source = """
#include <torch/extension.h>

__global__ void hardswish_relu_kernel(const float* input, float* output, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        // HardSwish formula: x * relu6(x + 3) / 6
        float temp = fmaxf(0.0f, fminf(x + 3.0f, 6.0f));
        output[idx] = x * temp / 6.0f;
    }
}

torch::Tensor hardswish_relu_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    hardswish_relu_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), num_elements
    );
    return output;
}
"""

cpp_src = """
torch::Tensor hardswish_relu_cuda(torch::Tensor input);
"""

# Compile and load the CUDA extension
activation_extension = load_inline(
    name='activation_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['hardswish_relu_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = self.conv(x)
        x = activation_extension.hardswish_relu_cuda(x)
        return x