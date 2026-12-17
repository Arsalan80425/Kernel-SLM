import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for depthwise convolution with square kernel
source = """
#include <torch/extension.h>

__global__ void depthwise_conv2d_kernel(const float* input, float* output, int in_channels, int H, int W, int kernel_size, int stride, int padding, int dilation) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= output_num_elements) return;

    int n = idx / (in_channels * H_out * W_out);
    int c = (idx / (H_out * W_out)) % in_channels;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in = h_in_start + kh * dilation;
        if (h_in >= 0 && h_in < H) {
            sum += input[n * in_channels * H * W + c * H * W + h_in * W + w_in_start];
        }
    }
    output[idx] = sum;
}

torch::Tensor depthwise_conv2d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int H_out = (H + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int W_out = (W + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    auto output = torch::empty({N, C, H_out, W_out}, input.options());

    int output_num_elements = output.numel();
    int block_size = 256;
    int grid_size = (output_num_elements + block_size - 1) / block_size;

    depthwise_conv2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        C,
        H,
        W,
        kernel_size,
        stride,
        padding,
        dilation
    );

    return output;
}
"""

cpp_src = """
torch::Tensor depthwise_conv2d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation);
"""

# Load the CUDA extension
depthwise_conv = load_inline(
    name='depthwise_conv',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['depthwise_conv2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, in_channels, kernel_size=(kernel_size, 1), stride=stride, padding=padding, dilation=dilation, groups=in_channels, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return depthwise_conv.depthwise_conv2d_cuda(x, self.conv2d.kernel_size[0], self.conv2d.stride[0], self.conv2d.padding[0], self.conv2d.dilation[0])