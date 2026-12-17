import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for pointwise 2D convolution
source = """
#include <torch/extension.h>

__global__ void pointwise_conv2d_kernel(const float* input, float* output, int in_channels, int out_channels, int batch_size, int height, int width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * height * width;
    if (idx >= total_elements) return;

    int n = idx / (out_channels * height * width);
    int remaining = idx % (out_channels * height * width);
    int oc = remaining / (height * width);
    remaining %= (height * width);
    int h = remaining / width;
    int w = remaining % width;

    output[idx] = input[n * in_channels * height * width + oc * height * width + h * width + w];
}

torch::Tensor pointwise_conv2d_cuda(torch::Tensor input, int in_channels, int out_channels) {
    auto output = torch::empty({input.size(0), out_channels, input.size(2), input.size(3)}, input.options());
    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    pointwise_conv2d_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        in_channels,
        out_channels,
        input.size(0),
        input.size(2),
        input.size(3)
    );
    return output;
}
"""

cpp_src = """
torch::Tensor pointwise_conv2d_cuda(torch::Tensor input, int in_channels, int out_channels);
"""

# Load the CUDA extension
pointwise_conv = load_inline(
    name='pointwise_conv',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['pointwise_conv2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, bias: bool = False):
        super().__init__()
        self.conv1d = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return pointwise_conv.pointwise_conv2d_cuda(x, self.conv1d.in_channels, self.conv1d.out_channels)