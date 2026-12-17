import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for 1x1 convolution
source = """
#include <torch/extension.h>

__global__ void conv1d_1x1_kernel(
    const float* input,
    const float* weight,
    float* output,
    float* bias,
    int N,
    int C_in,
    int C_out,
    int H,
    int W
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C_out * H * W;
    if (idx >= total_elements) return;

    // Calculate output indices
    int n = idx / (C_out * H * W);
    int remainder = idx % (C_out * H * W);
    int c_out = remainder / (H * W);
    remainder %= (H * W);
    int h = remainder / W;
    int w = remainder % W;

    float val = 0.0f;
    for (int k = 0; k < C_in; ++k) {
        val += input[((n * C_in + k) * H + h) * W + w] * weight[k * C_out + c_out];
    }

    if (bias) {
        val += bias[c_out];
    }

    output[((n * C_out + c_out) * H + h) * W + w] = val;
}

torch::Tensor conv1d_1x1_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int C_out = weight.size(0);
    int H = input.size(2);
    int W = input.size(3);

    auto output = torch::empty({N, C_out, H, W}, input.options());

    int total_elements = N * C_out * H * W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv1d_1x1_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        bias ? bias.const_data_ptr<float>() : nullptr,
        N, C_in, C_out, H, W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv1d_1x1_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias);
"""

# Compile and load the CUDA extension
conv1d_1x1 = load_inline(
    name='conv1d_1x1',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv1d_1x1_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, bias: bool = False):
        super().__init__()
        self.conv1d = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv1d_1x1.conv1d_1x1_cuda(x, self.conv1d.weight, self.conv1d.bias if self.conv1d.bias is not None else torch.tensor([]))