import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused ReLU + bias addition
source = """
#include <torch/extension.h>

__global__ void fused_relu_add_kernel(const float* input, const float* bias, float* output, int num_elements, int out_channels) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        const int channel = (idx / (height * width)) % out_channels;
        output[idx] = fmaxf(input[idx], 0.0f) + bias[channel];
    }
}

torch::Tensor fused_relu_add_cuda(torch::Tensor input, torch::Tensor bias) {
    const int num_elements = input.numel();
    const int out_channels = bias.size(0);
    auto output = torch::empty_like(input);
    
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;
    
    fused_relu_add_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements,
        out_channels
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_relu_add_cuda(torch::Tensor input, torch::Tensor bias);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_relu_add_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))  # Maintain original parameter name

    def forward(self, x):
        x = self.conv(x)
        return fused_ops.fused_relu_add_cuda(x, self.bias)