import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for optimized depthwise convolution
source = """
#include <torch/extension.h>

__global__ void depthwise_conv2d_kernel(const float* input, float* output, int batch_size, int in_channels, int input_height, int input_width, int kernel_size, int stride, int padding, int dilation, float* bias, int output_height, int output_width) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch_size * in_channels * output_height * output_width) return;

    // Extract output element indices
    int n = index / (in_channels * output_height * output_width);
    int c = (index / (output_height * output_width)) % in_channels;
    int h_out = (index / output_width) % output_height;
    int w_out = index % output_width;

    // Calculate input window
    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;

    // Apply kernel
    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in = h_start + kh * dilation;
        if (h_in < 0 || h_in >= input_height) continue;
        for (int cw = 0; cw < 1; ++cw) {  // kernel_width = 1
            int w_in = w_start + cw * dilation;
            if (w_in < 0 || w_in >= input_width) continue;
            sum += input[n * in_channels * input_height * input_width + c * input_height * input_width + h_in * input_width + w_in];
        }
    }

    // Apply bias if present
    if (bias) sum += bias[c];

    // Write to output
    output[n * in_channels * output_height * output_width + c * output_height * output_width + h_out * output_width + w_out] = sum;
}

torch::Tensor depthwise_conv2d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation, bool bias) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (batch, channels, height, width)");
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);

    // Calculate output dimensions
    int output_height = (input_height + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int output_width = (input_width + 2 * padding - dilation * (1 - 1) - 1) / stride + 1;

    torch::Tensor output = torch::empty({batch_size, in_channels, output_height, output_width}, input.options());

    // Prepare bias pointer
    const float* bias_ptr = bias ? output.data_ptr<float>() : nullptr;

    // Launch kernel
    int num_elements = batch_size * in_channels * output_height * output_width;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    depthwise_conv2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        input_height,
        input_width,
        kernel_size,
        stride,
        padding,
        dilation,
        bias_ptr,
        output_height,
        output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor depthwise_conv2d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation, bool bias);
"""

# Load the CUDA extension
depthwise_conv2d = load_inline(
    name='depthwise_conv2d',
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
        return depthwise_conv2d.depthwise_conv2d_cuda(x, self.conv2d.kernel_size[0], self.conv2d.stride[0], self.conv2d.padding[0], self.conv2d.dilation[0], self.conv2d.bias is not None)