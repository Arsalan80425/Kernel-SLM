import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d + Clamp + Div
source = """
#include <torch/extension.h>

__global__ void conv_transpose_clamp_div_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int input_depth, int input_height, int input_width,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_depth, int output_height, int output_width,
    float min_value, float divisor,
    int kernel_size_total,
    int input_stride_d, int input_stride_h, int input_stride_w,
    int weight_stride_cin, int weight_stride_cout,
    int weight_stride_d, int weight_stride_h, int weight_stride_w
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch_size * out_channels * output_depth * output_height * output_width) return;

    // Calculate output indices
    int n = index / (out_channels * output_depth * output_height * output_width);
    int remaining = index % (out_channels * output_depth * output_height * output_width);
    int c_out = remaining / (output_depth * output_height * output_width);
    remaining %= (output_depth * output_height * output_width);
    int d_out = remaining / (output_height * output_width);
    remaining %= (output_height * output_width);
    int h_out = remaining / output_width;
    int w_out = remaining % output_width;

    // Calculate input indices for each input channel
    float sum = 0.0f;
    for (int c_in = 0; c_in < in_channels; ++c_in) {
        int input_d_start = d_out * stride_d - padding_d;
        int input_h_start = h_out * stride_h - padding_h;
        int input_w_start = w_out * stride_w - padding_w;

        for (int kd = 0; kd < kernel_d; ++kd) {
            int input_d = input_d_start + kd;
            if (input_d < 0 || input_d >= input_depth) continue;

            for (int kh = 0; kh < kernel_h; ++kh) {
                int input_h = input_h_start + kh;
                if (input_h < 0 || input_h >= input_height) continue;

                for (int kw = 0; kw < kernel_w; ++kw) {
                    int input_w = input_w_start + kw;
                    if (input_w < 0 || input_w >= input_width) continue;

                    int input_offset = n * in_channels * input_depth * input_height * input_width +
                                       c_in * input_depth * input_height * input_width +
                                       input_d * input_height * input_width +
                                       input_h * input_width +
                                       input_w;

                    int weight_offset = c_out * in_channels * kernel_size_total +
                                        c_in * kernel_size_total +
                                        kd * kernel_h * kernel_w +
                                        kh * kernel_w +
                                        kw;

                    sum += input[input_offset] * weight[weight_offset];
                }
            }
        }
    }

    sum += bias[c_out];
    sum = fmaxf(sum, min_value);
    output[index] = sum / divisor;
}

torch::Tensor conv_transpose_clamp_div_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    float min_value,
    float divisor
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int out_channels = weight.size(0);
    int kernel_d = kernel_size;
    int kernel_h = kernel_size;
    int kernel_w = kernel_size;
    int kernel_size_total = kernel_d * kernel_h * kernel_w;

    int output_depth = (input_depth + 2 * padding - kernel_size) / stride + 1;
    int output_height = (input_height + 2 * padding - kernel_size) / stride + 1;
    int output_width = (input_width + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({batch_size, out_channels, output_depth, output_height, output_width}, input.options());

    int total_elements = batch_size * out_channels * output_depth * output_height * output_width;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    int input_stride_d = input.stride(2);
    int input_stride_h = input.stride(3);
    int input_stride_w = input.stride(4);

    int weight_stride_cin = weight.stride(1);
    int weight_stride_cout = weight.stride(0);
    int weight_stride_d = weight.stride(2);
    int weight_stride_h = weight.stride(3);
    int weight_stride_w = weight.stride(4);

    conv_transpose_clamp_div_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        input_depth, input_height, input_width,
        kernel_d, kernel_h, kernel_w,
        stride, stride, stride,
        padding, padding, padding,
        output_depth, output_height, output_width,
        min_value, divisor,
        kernel_size_total,
        input_stride_d, input_stride_h, input_stride_w,
        weight_stride_cin, weight_stride_cout,
        weight_stride_d, weight_stride_h, weight_stride_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_clamp_div_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    float min_value,
    float divisor
);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_clamp_div_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, min_value, divisor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.min_value = min_value
        self.divisor = divisor

    def forward(self, x):
        kernel_size = self.conv_transpose.kernel_size[0]
        stride = self.conv_transpose.stride[0]
        padding = self.conv_transpose.padding[0]
        return conv_ext.conv_transpose_clamp_div_cuda(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias,
            kernel_size,
            stride,
            padding,
            self.min_value,
            self.divisor
        )