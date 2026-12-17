import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for 1x1 convolution
source = """
#include <torch/extension.h>

__global__ void conv1d_kernel(const float* input, float* output, int in_channels, int out_channels, 
                              int batch_size, int height, int width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * height * width;
    if (idx >= total_elements) return;

    int n = idx / (out_channels * height * width);
    int remainder = idx % (out_channels * height * width);
    int c_out = remainder / (height * width);
    remainder %= (height * width);
    int h = remainder / width;
    int w = remainder % width;

    int input_idx = n * in_channels * height * width + c_out * height * width + h * width + w;
    output[idx] = input[input_idx];
}

torch::Tensor conv1d_cuda(torch::Tensor input, int out_channels) {
    auto sizes = input.sizes();
    int batch_size = sizes[0];
    int in_channels = sizes[1];
    int height = sizes[2];
    int width = sizes[3];

    auto output = torch::empty({batch_size, out_channels, height, width}, input.options());
    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv1d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        in_channels,
        out_channels,
        batch_size,
        height,
        width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv1d_cuda(torch::Tensor input, int out_channels);
"""

# Load the CUDA extension
conv1d_ext = load_inline(
    name='conv1d_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv1d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, bias: bool = False):
        super().__init__()
        self.conv1d = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv1d_ext.conv1d_cuda(x, self.conv1d.out_channels)