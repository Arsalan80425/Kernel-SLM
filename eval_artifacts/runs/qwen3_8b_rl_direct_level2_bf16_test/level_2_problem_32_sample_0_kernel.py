import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + Scale + Min
source = """
#include <torch/extension.h>

__global__ void conv_scale_min_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int height,
    int width,
    int kernel_size,
    float scale_factor
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * height * width) return;

    int b = idx / (out_channels * height * width);
    int remaining = idx % (out_channels * height * width);
    int c = remaining / (height * width);
    int hw = remaining % (height * width);
    int h = hw / width;
    int w = hw % width;

    float sum = 0.0f;
    for (int i = 0; i < in_channels; ++i) {
        int input_idx = b * in_channels * height * width + i * height * width + h * width + w;
        float val = input[input_idx];
        val = val * scale_factor;
        sum += val;
    }

    output[idx] = sum / in_channels;
}

torch::Tensor conv_scale_min_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float scale_factor
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int out_channels = weight.size(0);
    int height = input.size(2);
    int width = input.size(3);

    auto output = torch::empty({batch_size, out_channels, height, width}, input.options());

    int total_elements = batch_size * out_channels * height * width;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_scale_min_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        height,
        width,
        weight.size(2),
        scale_factor
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_scale_min_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float scale_factor);
"""

# Load the CUDA extension
conv_scale_min = load_inline(
    name='conv_scale_min',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_scale_min_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scale_factor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.scale_factor = scale_factor

    def forward(self, x):
        return conv_scale_min.conv_scale_min_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.scale_factor
        )