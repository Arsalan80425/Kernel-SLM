import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose_kernel(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int input_width,
    int input_height,
    int output_width,
    int output_height
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch_size * out_channels * output_height * output_width) return;

    int b = index / (out_channels * output_height * output_width);
    int remaining = index % (out_channels * output_height * output_width);
    int c_out = remaining / (output_height * output_width);
    remaining %= (output_height * output_width);
    int h_out = remaining / output_width;
    int w_out = remaining % output_width;

    int start_h = h_out * stride - padding;
    int start_w = w_out * stride - padding;

    float sum = 0.0f;
    for (int c_in = 0; c_in < in_channels; ++c_in) {
        for (int kh = 0; kh < kernel_size; ++kh) {
            int h_in = start_h + kh;
            if (h_in < 0 || h_in >= input_height) continue;
            for (int kw = 0; kw < kernel_size; ++kw) {
                int w_in = start_w + kw;
                if (w_in < 0 || w_in >= input_width) continue;
                int input_idx = b * in_channels * input_height * input_width +
                                c_in * input_height * input_width +
                                h_in * input_width +
                                w_in;
                int weight_idx = c_out * in_channels * kernel_size * kernel_size +
                                 c_in * kernel_size * kernel_size +
                                 kh * kernel_size +
                                 kw;
                sum += input[input_idx] * weight[weight_idx];
            }
        }
    }
    output[index] = sum;
}

torch::Tensor conv_transpose_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding,
    int dilation
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_width = input.size(3);
    int input_height = input.size(2);
    int kernel_size = weight.size(2);
    int out_channels = weight.size(0);
    int output_width = (input_width + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int output_height = (input_height + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    auto output = torch::empty({batch_size, out_channels, output_height, output_width}, input.options());

    int num_elements = batch_size * out_channels * output_height * output_width;
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    conv_transpose_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        dilation,
        input_width,
        input_height,
        output_width,
        output_height
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_cuda(torch::Tensor input, torch::Tensor weight, int stride, int padding, int dilation);
"""

# Load the CUDA extension
conv_transpose_extension = load_inline(
    name='conv_transpose_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, (kernel_size, kernel_size), stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose_extension.conv_transpose_cuda(
            x,
            self.conv2d.weight,
            self.conv2d.stride[0],
            self.conv2d.padding[0],
            self.conv2d.dilation[0]
        )