import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused min, add, and scale operations
source = """
#include <torch/extension.h>

__global__ void fused_min_add_scale_kernel(
    const float* input,
    const float* bias,
    float scaling_factor,
    float constant_value,
    float* output,
    int batch_size,
    int out_channels,
    int height,
    int width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * height * width;
    if (idx >= total_elements) return;

    // Calculate output indices
    int b = idx / (out_channels * height * width);
    int remaining = idx % (out_channels * height * width);
    int c = remaining / (height * width);
    remaining %= (height * width);
    int h = remaining / width;
    int w = remaining % width;

    // Get input value
    int input_idx = b * out_channels * height * width + c * height * width + h * width + w;
    float x = input[input_idx];

    // Compute min with constant
    float min_val = fminf(x, constant_value);

    // Add bias and scale
    float bias_val = bias[c];
    output[idx] = (min_val + bias_val) * scaling_factor;
}

torch::Tensor fused_min_add_scale_cuda(
    torch::Tensor input,
    torch::Tensor bias,
    float scaling_factor,
    float constant_value
) {
    auto output = torch::empty_like(input);
    int64_t total_elements = input.numel();
    int batch_size = input.size(0);
    int out_channels = input.size(1);
    int height = input.size(2);
    int width = input.size(3);

    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_min_add_scale_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        scaling_factor,
        constant_value,
        output.mutable_data_ptr<float>(),
        batch_size,
        out_channels,
        height,
        width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_min_add_scale_cuda(
    torch::Tensor input,
    torch::Tensor bias,
    float scaling_factor,
    float constant_value
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_min_add_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, constant_value, bias_shape, scaling_factor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.constant_value = constant_value
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = self.conv(x)
        return fused_ops.fused_min_add_scale_cuda(x, self.bias, self.scaling_factor, self.constant_value)