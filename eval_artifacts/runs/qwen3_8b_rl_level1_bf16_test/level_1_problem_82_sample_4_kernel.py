import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused depthwise convolution with optional bias
source = """
#include <torch/extension.h>

__global__ void depthwise_conv2d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int in_channels,
    int kernel_size,
    int stride,
    int padding,
    int batch_size,
    int input_height,
    int input_width,
    int output_height,
    int output_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * in_channels * output_height * output_width) return;

    // Decompose idx into output dimensions
    int n = idx / (in_channels * output_height * output_width);
    int remainder = idx % (in_channels * output_height * output_width);
    int c = remainder / (output_height * output_width);
    remainder %= (output_height * output_width);
    int h_out = remainder / output_width;
    int w_out = remainder % output_width;

    float sum = 0.0f;

    // Calculate input window start positions
    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;

    // Iterate over kernel window
    for(int kh=0; kh<kernel_size; ++kh) {
        for(int kw=0; kw<kernel_size; ++kw) {
            int h_in = h_start + kh;
            int w_in = w_start + kw;

            // Check if window is within bounds
            if(h_in >=0 && h_in < input_height && w_in >=0 && w_in < input_width) {
                int input_idx = n * in_channels * input_height * input_width +
                                c * input_height * input_width +
                                h_in * input_width +
                                w_in;
                sum += input[input_idx] * weight[kh*kernel_size + kw];
            }
        }
    }

    // Apply bias if present
    if(bias) {
        sum += bias[c];
    }

    // Write output
    int output_idx = n * in_channels * output_height * output_width +
                     c * output_height * output_width +
                     h_out * output_width +
                     w_out;
    output[output_idx] = sum;
}

torch::Tensor depthwise_conv2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding
) {
    int in_channels = input.size(1);
    int batch_size = input.size(0);
    int input_height = input.size(2);
    int input_width = input.size(3);

    // Calculate output dimensions
    int output_height = (input_height + 2*padding - kernel_size) / stride + 1;
    int output_width = (input_width + 2*padding - kernel_size) / stride + 1;

    auto output = torch::empty({batch_size, in_channels, output_height, output_width}, input.options());

    int total_elements = batch_size * in_channels * output_height * output_width;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    depthwise_conv2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        in_channels,
        kernel_size,
        stride,
        padding,
        batch_size,
        input_height,
        input_width,
        output_height,
        output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor depthwise_conv2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding
);
"""

# Load the CUDA extension
depthwise_conv = load_inline(
    name='depthwise_conv',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['depthwise_conv2d_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, padding=padding, groups=in_channels, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return depthwise_conv.depthwise_conv2d_cuda(
            x,
            self.conv2d.weight,
            self.conv2d.bias if self.conv2d.bias is not None else torch.empty(0),
            self.conv2d.kernel_size[0],
            self.conv2d.stride[0],
            self.conv2d.padding[0]
        )