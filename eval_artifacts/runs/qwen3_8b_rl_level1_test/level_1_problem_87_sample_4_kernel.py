import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for 1x1 convolution
source = """
#include <torch/extension.h>

__global__ void conv1d_kernel(const float* input, const float* weight, const float* bias,
                             int in_channels, int out_channels,
                             int batch_size, int height, int width,
                             float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * height * width;
    if (idx >= total_elements) return;

    // Calculate 4D indices
    int b = idx / (out_channels * height * width);
    int remaining = idx % (out_channels * height * width);
    int c_out = remaining / (height * width);
    remaining %= (height * width);
    int h = remaining / width;
    int w = remaining % width;

    // Calculate input channel index
    int c_in = c_out;

    // Compute output value
    float val = input[b * in_channels * height * width + c_in * height * width + h * width + w];
    val *= weight[c_out * in_channels + c_in];
    
    // Add bias if present
    if (bias) val += bias[c_out];
    
    output[idx] = val;
}

torch::Tensor conv1d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (batch, channels, height, width)");
    TORCH_CHECK(weight.dim() == 2, "Weight must be 2D (out_channels, in_channels)");
    
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int height = input.size(2);
    int width = input.size(3);
    int out_channels = weight.size(0);

    auto output = torch::empty({batch_size, out_channels, height, width}, input.options());

    int total_elements = batch_size * out_channels * height * width;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv1d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        in_channels,
        out_channels,
        batch_size,
        height,
        width,
        output.data_ptr<float>()
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv1d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias);
"""

# Compile and load the CUDA extension
conv1d_extension = load_inline(
    name='conv1d_extension',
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
        return conv1d_extension.conv1d_cuda(
            x,
            self.conv1d.weight,
            self.conv1d.bias if self.conv1d.bias is not None else torch.empty(0)
        )