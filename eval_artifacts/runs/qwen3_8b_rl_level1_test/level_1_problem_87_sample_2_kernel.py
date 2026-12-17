import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for 1x1 convolution (element-wise multiplication with weight and optional bias)
source = """
#include <torch/extension.h>

__global__ void conv1d_kernel(const float* input, const float* weight, float* output, int batch_size, int in_channels, int out_channels, int height, int width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * height * width) return;

    // Calculate output indices
    int b = idx / (out_channels * height * width);
    int remaining = idx % (out_channels * height * width);
    int oc = remaining / (height * width);
    remaining %= (height * width);
    int h = remaining / width;
    int w = remaining % width;

    // Calculate sum across input channels
    float sum = 0.0f;
    for(int c = 0; c < in_channels; ++c) {
        int input_idx = b * in_channels * height * width + c * height * width + h * width + w;
        sum += input[input_idx] * weight[oc * in_channels + c];
    }

    // Add bias if present
    output[idx] = sum;
}

torch::Tensor conv1d_cuda(torch::Tensor input, torch::Tensor weight, bool bias_available, torch::Tensor bias) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int out_channels = weight.size(0);
    int height = input.size(2);
    int width = input.size(3);
    auto output = torch::empty({batch_size, out_channels, height, width}, input.options());

    int total_elements = batch_size * out_channels * height * width;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    // Determine bias pointer
    float* bias_ptr = bias_available ? bias.data_ptr<float>() : nullptr;

    conv1d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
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
torch::Tensor conv1d_cuda(torch::Tensor input, torch::Tensor weight, bool bias_available, torch::Tensor bias);
"""

# Load the CUDA extension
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
        weight = self.conv1d.weight
        bias_available = self.conv1d.bias is not None
        bias = self.conv1d.bias if bias_available else torch.tensor([])
        return conv1d_extension.conv1d_cuda(x, weight, bias_available, bias)