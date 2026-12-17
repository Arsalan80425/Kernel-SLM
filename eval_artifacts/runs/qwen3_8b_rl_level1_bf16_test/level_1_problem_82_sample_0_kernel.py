import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused depthwise convolution
source = """
#include <torch/extension.h>

__global__ void fused_conv2d_kernel(
    const float* input,
    const float* weights,
    float* output,
    int N, int C, int H, int W,
    int kernel_size, int stride, int padding,
    int out_H, int out_W
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * out_H * out_W) return;

    int n = idx / (C * out_H * out_W);
    int remainder = idx % (C * out_H * out_W);
    int c = remainder / (out_H * out_W);
    remainder = remainder % (out_H * out_W);
    int oh = remainder / out_W;
    int ow = remainder % out_W;

    float sum = 0.0f;
    int input_h_start = oh * stride - padding;
    int input_w_start = ow * stride - padding;

    for (int i = 0; i < kernel_size; ++i) {
        int input_h = input_h_start + i;
        if (input_h < 0 || input_h >= H) continue;
        for (int j = 0; j < kernel_size; ++j) {
            int input_w = input_w_start + j;
            if (input_w < 0 || input_w >= W) continue;
            int input_idx = n * C * H * W + c * H * W + input_h * W + input_w;
            sum += input[input_idx] * weights[i * kernel_size + j];
        }
    }

    output[idx] = sum;
}

torch::Tensor fused_conv2d_cuda(
    torch::Tensor input,
    torch::Tensor weights,
    int stride,
    int padding
) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int kernel_size = weights.size(2);
    int out_H = (H + 2 * padding - kernel_size) / stride + 1;
    int out_W = (W + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({N, C, out_H, out_W}, input.options());

    int total_elements = N * C * out_H * out_W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weights.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W,
        kernel_size, stride, padding,
        out_H, out_W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv2d_cuda(torch::Tensor input, torch::Tensor weights, int stride, int padding);
"""

# Load the CUDA extension
fused_conv = load_inline(
    name='fused_conv',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv2d_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, padding=padding, groups=in_channels, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_conv.fused_conv2d_cuda(
            x,
            self.conv2d.weight,
            self.conv2d.stride[0],
            self.conv2d.padding[0]
        )