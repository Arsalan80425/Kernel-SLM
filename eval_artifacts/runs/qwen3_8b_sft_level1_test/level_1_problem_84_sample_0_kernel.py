import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for depthwise 2D convolution
source = """
#include <torch/extension.h>

__global__ void depthwise_conv2d_kernel(
    const float* input,
    float* output,
    int in_channels,
    int kernel_size,
    int stride,
    int padding,
    int batch_size,
    int height_in,
    int width_in,
    int height_out,
    int width_out
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch_size * height_out * width_out) return;

    // Calculate output coordinates
    int n = index / (height_out * width_out);
    int remaining = index % (height_out * width_out);
    int h_out = remaining / width_out;
    int w_out = remaining % width_out;

    // Calculate input start positions
    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;

    // Initialize sum
    float sum = 0.0f;

    // Iterate over input channels
    for (int c = 0; c < in_channels; ++c) {
        // Calculate input window positions
        int h_in_start = h_start + c * kernel_size;
        int w_in_start = w_start;

        // Check if window is within bounds
        if (h_in_start < 0 || h_in_start >= height_in || w_in_start < 0 || w_in_start >= width_in) {
            continue;
        }

        // Apply kernel
        for (int kh = 0; kh < kernel_size; ++kh) {
            int h_in = h_in_start + kh;
            if (h_in < 0 || h_in >= height_in) continue;
            for (int kw = 0; kw < kernel_size; ++kw) {
                int w_in = w_in_start + kw;
                if (w_in < 0 || w_in >= width_in) continue;
                sum += input[n * in_channels * height_in * width_in + c * height_in * width_in + h_in * width_in + w_in];
            }
        }
    }

    // Write output
    output[n * height_out * width_out + h_out * width_out + w_out] = sum;
}

torch::Tensor depthwise_conv2d_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding
) {
    int in_channels = input.size(1);
    int height_in = input.size(2);
    int width_in = input.size(3);
    int height_out = (height_in + 2 * padding - kernel_size) / stride + 1;
    int width_out = (width_in + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({input.size(0), in_channels, height_out, width_out}, input.options());

    int total_elements = input.size(0) * height_out * width_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    depthwise_conv2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        in_channels,
        kernel_size,
        stride,
        padding,
        input.size(0),
        height_in,
        width_in,
        height_out,
        width_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor depthwise_conv2d_cuda(torch::Tensor input, int kernel_size, int stride, int padding);
"""

# Load the CUDA extension
depthwise_conv_cuda = load_inline(
    name='depthwise_conv_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['depthwise_conv2d_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size=(kernel_size, kernel_size), stride=stride, padding=padding, groups=in_channels, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return depthwise_conv_cuda.depthwise_conv2d_cuda(x, self.conv2d.kernel_size[0], self.conv2d.stride[0], self.conv2d.padding[0])