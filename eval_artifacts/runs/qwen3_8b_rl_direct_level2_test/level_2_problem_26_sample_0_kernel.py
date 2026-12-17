import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d + Add + HardSwish
source = """
#include <torch/extension.h>

__global__ void conv_transpose_add_hardswish_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int input_depth, int input_height, int input_width,
    int output_depth, int output_height, int output_width,
    int kernel_depth, int kernel_height, int kernel_width,
    int stride_depth, int stride_height, int stride_width,
    int padding_depth, int padding_height, int padding_width,
    int output_padding_depth, int output_padding_height, int output_padding_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * output_depth * output_height * output_width) return;

    // Calculate output indices
    int n = idx / (out_channels * output_depth * output_height * output_width);
    int c_out = (idx / (output_depth * output_height * output_width)) % out_channels;
    int d_out = (idx / (output_height * output_width)) % output_depth;
    int h_out = (idx / output_width) % output_height;
    int w_out = idx % output_width;

    // Calculate input indices
    int d_in_start = d_out * stride_depth - padding_depth;
    int h_in_start = h_out * stride_height - padding_height;
    int w_in_start = w_out * stride_width - padding_width;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_depth; ++kd) {
        int d_in = d_in_start + kd;
        if (d_in < 0 || d_in >= input_depth) continue;
        for (int kh = 0; kh < kernel_height; ++kh) {
            int h_in = h_in_start + kh;
            if (h_in < 0 || h_in >= input_height) continue;
            for (int kw = 0; kw < kernel_width; ++kw) {
                int w_in = w_in_start + kw;
                if (w_in < 0 || w_in >= input_width) continue;

                int c_in = (c_out * kernel_depth * kernel_height * kernel_width + kd * kernel_height * kernel_width + kh * kernel_width + kw) / (kernel_depth * kernel_height * kernel_width);
                if (c_in >= in_channels) continue;

                int input_idx = n * in_channels * input_depth * input_height * input_width +
                                c_in * input_depth * input_height * input_width +
                                d_in * input_height * input_width +
                                h_in * input_width +
                                w_in;
                sum += input[input_idx] * weight[c_in * out_channels * kernel_depth * kernel_height * kernel_width +
                                               c_out * kernel_depth * kernel_height * kernel_width +
                                               kd * kernel_height * kernel_width +
                                               kh * kernel_width +
                                               kw];
            }
        }
    }

    sum += bias[c_out];
    float hardswish = sum * fminf(fmaxf(sum / 6.0f + 0.5f, 0.0f), 1.0f);
    output[idx] = hardswish;
}

torch::Tensor conv_transpose_add_hardswish_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int output_padding
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int out_channels = weight.size(0);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);
    int kernel_depth = kernel_size;
    int kernel_height = kernel_size;
    int kernel_width = kernel_size;
    int stride_depth = stride;
    int stride_height = stride;
    int stride_width = stride;
    int padding_depth = padding;
    int padding_height = padding;
    int padding_width = padding;
    int output_padding_depth = output_padding;
    int output_padding_height = output_padding;
    int output_padding_width = output_padding;

    int output_depth = (input_depth + 2 * padding_depth - kernel_depth + output_padding_depth) / stride_depth + 1;
    int output_height = (input_height + 2 * padding_height - kernel_height + output_padding_height) / stride_height + 1;
    int output_width = (input_width + 2 * padding_width - kernel_width + output_padding_width) / stride_width + 1;

    auto output = torch::empty({batch_size, out_channels, output_depth, output_height, output_width}, input.options());

    int total_elements = batch_size * out_channels * output_depth * output_height * output_width;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_add_hardswish_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        input_depth, input_height, input_width,
        output_depth, output_height, output_width,
        kernel_depth, kernel_height, kernel_width,
        stride_depth, stride_height, stride_width,
        padding_depth, padding_height, padding_width,
        output_padding_depth, output_padding_height, output_padding_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_add_hardswish_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size, int stride, int padding, int output_padding);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_add_hardswish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        return conv_ext.conv_transpose_add_hardswish_cuda(
            x,
            self.conv_transpose.weight,
            self.bias,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0],
            self.conv_transpose.output_padding[0]
        )