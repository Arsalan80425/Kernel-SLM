import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused depthwise convolution
source = """
#include <torch/extension.h>

__global__ void fused_depthwise_conv_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N, int C, int H, int W,
    int kernel_size,
    int stride,
    int padding
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H * W) return;

    int n = idx / (C * H * W);
    int remainder = idx % (C * H * W);
    int c = remainder / (H * W);
    remainder %= (H * W);
    int h = remainder / W;
    int w = remainder % W;

    int h_out = h / stride + 2 * padding - kernel_size + 1;
    int w_out = w / stride + 2 * padding - kernel_size + 1;

    int h_start = h / stride + padding;
    int w_start = w / stride + padding;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int h_in = h_start + kh;
            int w_in = w_start + kw;
            if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                sum += input[((n * C + c) * H + h_in) * W + w_in] * weight[kh * kernel_size + kw];
            }
        }
    }

    output[idx] = sum;
}

torch::Tensor fused_depthwise_conv_cuda(torch::Tensor input, torch::Tensor weight, int stride, int padding) {
    int kernel_size = weight.size(0);
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int H_out = (H + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({N, C, H_out, W_out}, input.options());

    int total_elements = N * C * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_depthwise_conv_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, H, W,
        kernel_size,
        stride,
        padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_depthwise_conv_cuda(torch::Tensor input, torch::Tensor weight, int stride, int padding);
"""

# Load the CUDA extension
fused_depthwise_conv = load_inline(
    name='fused_depthwise_conv',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_depthwise_conv_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, padding=padding, groups=in_channels, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_depthwise_conv.fused_depthwise_conv_cuda(x, self.conv2d.weight, self.conv2d.stride[0], self.conv2d.padding[0])