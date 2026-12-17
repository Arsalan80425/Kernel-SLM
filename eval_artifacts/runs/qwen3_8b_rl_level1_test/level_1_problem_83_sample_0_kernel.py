import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for depthwise convolution
source = """
#include <torch/extension.h>

__global__ void depthwise_conv2d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int in_channels,
    int input_height,
    int input_width,
    int output_height,
    int output_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = input->size(0) * in_channels * output_height * output_width;
    if (idx >= total_elements) return;

    int n = idx / (in_channels * output_height * output_width);
    int remaining = idx % (in_channels * output_height * output_width);
    int c = remaining / (output_height * output_width);
    remaining %= (output_height * output_width);
    int h_out = remaining / output_width;
    int w_out = remaining % output_width;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in = h_out * stride + kh * dilation - padding;
        if (h_in < 0 || h_in >= input_height) continue;
        for (int cw = 0; cw < in_channels; ++cw) {
            sum += input[n * in_channels * input_height * input_width + cw * input_height * input_width + h_in * input_width + w_out] * weight[cw * kernel_size + kh];
        }
    }
    output[idx] = sum;
}

torch::Tensor depthwise_conv2d_cuda(torch::Tensor input, torch::Tensor weight, int kernel_size, int stride, int padding, int dilation) {
    int in_channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);
    int output_height = (input_height + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int output_width = (input_width + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    auto output = torch::empty({input.size(0), in_channels, output_height, output_width}, input.options());

    int total_elements = input.size(0) * in_channels * output_height * output_width;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    depthwise_conv2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        kernel_size,
        stride,
        padding,
        dilation,
        in_channels,
        input_height,
        input_width,
        output_height,
        output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor depthwise_conv2d_cuda(torch::Tensor input, torch::Tensor weight, int kernel_size, int stride, int padding, int dilation);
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
        return depthwise_conv.depthwise_conv2d_cuda(
            x,
            self.conv2d.weight,
            self.conv2d.kernel_size[0],
            self.conv2d.stride[0],
            self.conv2d.padding[0],
            self.conv2d.dilation[0]
        )