import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for depthwise 1xK convolution
source = """
#include <torch/extension.h>

__global__ void depthwise_conv1d_kernel(
    const float* input,
    float* output,
    int N,
    int C,
    int H,
    int W,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H * W) return;

    // Calculate n, c, h, w from idx
    int n = idx / (C * H * W);
    int remainder = idx % (C * H * W);
    int c = remainder / (H * W);
    remainder = remainder % (H * W);
    int h = remainder / W;
    int w = remainder % W;

    // Compute output w based on kernel size, stride, padding, dilation
    int w_out = (w + 2*padding - dilation*(kernel_size-1) -1)/stride + 1;
    if (w_out < 0 || w_out >= W) return;

    // Compute sum over kernel_width
    float sum = 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
        int w_in = w + k*dilation - padding;
        if (w_in >=0 && w_in < W) {
            int input_idx = n * C * H * W + c * H * W + h * W + w_in;
            sum += input[input_idx];
        }
    }

    // Write output
    int output_idx = n * C * H * w_out + c * H * w_out + h;
    output[output_idx] = sum;
}

torch::Tensor depthwise_conv1d_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    // Input shape: (N, C, H, W)
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    // Output shape: (N, C, H, W_out)
    int W_out = (W + 2*padding - dilation*(kernel_size-1) -1)/stride + 1;

    auto output = torch::empty({N, C, H, W_out}, input.options());

    int total_elements = N * C * H * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    depthwise_conv1d_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W,
        kernel_size,
        stride,
        padding,
        dilation
    );

    return output;
}
"""

cpp_src = """
torch::Tensor depthwise_conv1d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation);
"""

# Load CUDA extension
depthwise_conv = load_inline(
    name='depthwise_conv',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['depthwise_conv1d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, in_channels, kernel_size=(kernel_size, 1), stride=stride, padding=padding, dilation=dilation, groups=in_channels, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return depthwise_conv.depthwise_conv1d_cuda(
            x,
            self.conv2d.kernel_size[0],
            self.conv2d.stride[0],
            self.conv2d.padding[0],
            self.conv2d.dilation[0]
        )