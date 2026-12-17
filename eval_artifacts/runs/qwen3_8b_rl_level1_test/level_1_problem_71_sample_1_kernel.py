import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int input_batch,
    int input_channels,
    int input_height,
    int input_width,
    int output_channels,
    int output_height,
    int output_width,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= input_batch * output_channels * output_height * output_width) {
        return;
    }

    int b = idx / (output_channels * output_height * output_width);
    int remaining = idx % (output_channels * output_height * output_width);
    int c_out = remaining / (output_height * output_width);
    remaining %= (output_height * output_width);
    int h_out = remaining / output_width;
    int w_out = remaining % output_width;

    int c_in = c_out * groups;
    int c_in_group = c_out % groups;
    int input_c = c_in_group * (input_channels / groups);

    int start_h = h_out * stride - padding;
    int start_w = w_out * stride - padding;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in = start_h + kh;
        if (h_in < 0 || h_in >= input_height) continue;
        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_in = start_w + kw;
            if (w_in < 0 || w_in >= input_width) continue;
            int input_idx = b * input_channels * input_height * input_width +
                            input_c * input_height * input_width +
                            h_in * input_width +
                            w_in;
            int weight_idx = c_in_group * (input_channels / groups) * kernel_size * kernel_size +
                             kh * kernel_size +
                             kw;
            sum += input[input_idx] * weight[weight_idx];
        }
    }
    output[idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding,
    int output_padding,
    int groups
) {
    int input_batch = input.size(0);
    int input_channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);

    int output_channels = weight.size(0);
    int kernel_size = weight.size(2);
    int output_height = (input_height + 2 * padding - kernel_size + stride) / stride + output_padding;
    int output_width = (input_width + 2 * padding - kernel_size + stride) / stride + output_padding;

    auto output = torch::empty({input_batch, output_channels, output_height, output_width}, input.options());

    int total_elements = input_batch * output_channels * output_height * output_width;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        input_batch,
        input_channels,
        input_height,
        input_width,
        output_channels,
        output_height,
        output_width,
        kernel_size,
        stride,
        padding,
        output_padding,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight, int stride, int padding, int output_padding, int groups);
"""

# Load the CUDA extension
conv_transpose_cuda = load_inline(
    name='conv_transpose_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose_cuda.conv_transpose2d_cuda(
            x,
            self.conv_transpose2d.weight,
            self.conv_transpose2d.stride[0],
            self.conv_transpose2d.padding[0],
            self.conv_transpose2d.output_padding[0],
            self.conv_transpose2d.groups
        )