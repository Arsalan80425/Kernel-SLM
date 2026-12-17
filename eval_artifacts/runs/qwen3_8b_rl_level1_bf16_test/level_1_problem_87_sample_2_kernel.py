import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused 1x1 convolution CUDA kernel
source = """
#include <torch/extension.h>

__global__ void conv1d_kernel(const float* input, const float* weight, const float* bias, float* output,
                              int batch_size, int in_channels, int out_channels, int H, int W) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_elements = batch_size * H * W * out_channels;
    if (idx >= total_elements) return;

    const int batch = idx / (H * W * out_channels);
    const int remainder = idx % (H * W * out_channels);
    const int hw = remainder / out_channels;
    const int h = hw / W;
    const int w = hw % W;
    const int out_channel = remainder % out_channels;

    float sum = 0.0f;
    for (int c = 0; c < in_channels; ++c) {
        const int input_idx = batch * in_channels * H * W + c * H * W + h * W + w;
        sum += input[input_idx] * weight[c * out_channels + out_channel];
    }

    if (bias) {
        sum += bias[out_channel];
    }

    output[idx] = sum;
}

torch::Tensor conv1d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    const int batch_size = input.size(0);
    const int in_channels = input.size(1);
    const int H = input.size(2);
    const int W = input.size(3);
    const int out_channels = weight.size(0);

    auto output = torch::empty({batch_size, out_channels, H, W}, input.options());

    const int total_elements = batch_size * H * W * out_channels;
    const int block_size = 256;
    const int grid_size = (total_elements + block_size - 1) / block_size;

    conv1d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        H,
        W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv1d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias);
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
        self.conv1d = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv1d_extension.conv1d_cuda(
            x,
            self.conv1d.weight,
            self.conv1d.bias if self.conv1d.bias is not None else torch.empty(0)
        )