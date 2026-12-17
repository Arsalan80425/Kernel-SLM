import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void conv_transpose_add_bias_scale_clamp_kernel(
    const float* input,
    const float* bias,
    float scaling_factor,
    float* output,
    int total_elements,
    int num_output_channels,
    int height,
    int width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    int c = idx / (height * width);
    int remaining = idx % (height * width);
    int h = remaining / width;
    int w = remaining % width;

    float val = input[idx];
    val += bias[c];
    val = fmaxf(0.0f, fminf(val, 1.0f));
    val *= scaling_factor;
    val = fmaxf(0.0f, fminf(val, 1.0f));
    val /= scaling_factor;
    output[idx] = val;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, float scaling_factor) {
    auto output = torch::empty_like(input);
    int total_elements = input.numel();
    int num_output_channels = input.size(1);
    int height = input.size(2);
    int width = input.size(3);

    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_add_bias_scale_clamp_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        scaling_factor,
        output.mutable_data_ptr<float>(),
        total_elements,
        num_output_channels,
        height,
        width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, float scaling_factor);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape, scaling_factor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_ops_cuda(x, self.bias, self.scaling_factor)