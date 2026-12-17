import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused CUDA kernel for bias, clamp, scale, and divide
source = """
#include <torch/extension.h>

__global__ void fused_bias_clamp_scale_div_kernel(
    const float* input,
    const float* bias,
    float scaling_factor,
    float* output,
    int batch_size,
    int channels,
    int height,
    int width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * channels * height * width) return;

    int b = idx / (channels * height * width);
    int c = (idx % (channels * height * width)) / (height * width);
    int h = (idx % (height * width)) / width;
    int w = idx % width;

    float val = input[idx];
    val += bias[c];
    val = fmaxf(0.0f, fminf(val, 1.0f));
    val *= scaling_factor;
    val = fmaxf(0.0f, fminf(val, 1.0f));
    val /= scaling_factor;

    output[idx] = val;
}

torch::Tensor fused_op_cuda(
    torch::Tensor input,
    torch::Tensor bias,
    float scaling_factor
) {
    auto output = torch::empty_like(input);
    int batch_size = input.size(0);
    int channels = input.size(1);
    int height = input.size(2);
    int width = input.size(3);

    int num_elements = batch_size * channels * height * width;
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_bias_clamp_scale_div_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        scaling_factor,
        output.data_ptr<float>(),
        batch_size,
        channels,
        height,
        width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_op_cuda(torch::Tensor input, torch::Tensor bias, float scaling_factor);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_op_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape, scaling_factor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = self.conv_transpose(x)
        return fused_ops.fused_op_cuda(x, self.bias, self.scaling_factor)