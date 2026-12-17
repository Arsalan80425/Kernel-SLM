import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused depthwise convolution with asymmetric kernel
source = """
#include <torch/extension.h>

__global__ void depthwise_conv_kernel(const float* input, const float* bias, float* output,
                                      int batch_size, int in_channels, int input_height,
                                      int input_width, int kernel_size, int stride,
                                      int padding, int dilation, int output_height,
                                      int output_width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * in_channels * output_height * output_width;
    if (idx >= total_elements) return;

    // Calculate output indices
    int batch = idx / (in_channels * output_height * output_width);
    int remainder = idx % (in_channels * output_height * output_width);
    int channel = remainder / (output_height * output_width);
    remainder = remainder % (output_height * output_width);
    int i = remainder / output_width;
    int j = remainder % output_width;

    // Calculate input start indices
    int start_h = i * stride - padding;
    int end_h = start_h + kernel_size * dilation;
    float sum = 0.0f;

    for (int kh = 0; kh < kernel_size; ++kh) {
        int h = start_h + kh * dilation;
        if (h < 0 || h >= input_height) continue;
        sum += input[batch * in_channels * input_height * input_width +
                     channel * input_height * input_width +
                     h * input_width +
                     j];
    }

    // Apply bias if present
    if (bias) {
        sum += bias[channel];
    }

    output[idx] = sum;
}

torch::Tensor depthwise_conv_cuda(torch::Tensor input, torch::Tensor bias, int kernel_size, int stride,
                                  int padding, int dilation) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);

    // Calculate output dimensions
    int output_height = (input_height + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int output_width = input_width;

    auto output = torch::empty({batch_size, in_channels, output_height, output_width}, input.options());

    int total_elements = batch_size * in_channels * output_height * output_width;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    // Determine bias pointer
    const float* bias_ptr = bias.defined() ? bias.data_ptr<float>() : nullptr;

    depthwise_conv_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        bias_ptr,
        output.data_ptr<float>(),
        batch_size, in_channels, input_height,
        input_width, kernel_size, stride,
        padding, dilation, output_height,
        output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor depthwise_conv_cuda(torch::Tensor input, torch::Tensor bias, int kernel_size, int stride,
                                  int padding, int dilation);
"""

# Load the CUDA extension
depthwise_conv = load_inline(
    name='depthwise_conv',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['depthwise_conv_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, in_channels, kernel_size=(kernel_size, 1), 
                               stride=stride, padding=padding, dilation=dilation, 
                               groups=in_channels, bias=bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return depthwise_conv.depthwise_conv_cuda(
            x, 
            self.conv2d.bias if self.conv2d.bias is not None else torch.empty(0),
            self.conv2d.kernel_size[0],
            self.conv2d.stride[0],
            self.conv2d.padding[0],
            self.conv2d.dilation[0]
        )