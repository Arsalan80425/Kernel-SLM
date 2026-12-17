import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for pointwise 2D convolution
source = """
#include <torch/extension.h>

__global__ void pointwise_conv_kernel(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int height,
    int width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * height * width) return;

    int b = idx / (height * width);
    int hw = idx % (height * width);
    int h = hw / width;
    int w = hw % width;

    float sum = 0.0f;
    for (int c = 0; c < in_channels; ++c) {
        sum += input[b * in_channels * height * width + c * height * width + h * width + w] * weight[c * out_channels + b];
    }
    output[b * out_channels * height * width + h * width + w] = sum;
}

torch::Tensor pointwise_conv_cuda(
    torch::Tensor input,
    torch::Tensor weight
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int height = input.size(2);
    int width = input.size(3);
    int out_channels = weight.size(0);

    auto output = torch::empty({batch_size, out_channels, height, width}, input.options());

    int total_elements = batch_size * height * width;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    pointwise_conv_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        weight.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        height,
        width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor pointwise_conv_cuda(torch::Tensor input, torch::Tensor weight);
"""

# Load the CUDA extension
pointwise_conv = load_inline(
    name='pointwise_conv',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['pointwise_conv_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, bias: bool = False):
        super().__init__()
        self.conv1d = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return pointwise_conv.pointwise_conv_cuda(x, self.conv1d.weight)