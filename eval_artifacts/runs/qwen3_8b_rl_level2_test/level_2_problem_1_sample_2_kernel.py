import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ReLU and bias addition
source = """
#include <torch/extension.h>

__global__ void relu_add_bias_kernel(const float* input, const float* bias, float* output, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        output[idx] = fmaxf(input[idx], 0.0f) + bias[idx];
    }
}

torch::Tensor relu_add_bias_cuda(torch::Tensor input, torch::Tensor bias) {
    auto output = torch::empty_like(input);
    const int num_elements = input.numel();
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;
    relu_add_bias_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), bias.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor relu_add_bias_cuda(torch::Tensor input, torch::Tensor bias);
"""

# Load the CUDA extension
relu_add_bias = load_inline(
    name='relu_add_bias',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['relu_add_bias_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = self.conv(x)
        x = relu_add_bias.relu_add_bias_cuda(x, self.bias)
        return x