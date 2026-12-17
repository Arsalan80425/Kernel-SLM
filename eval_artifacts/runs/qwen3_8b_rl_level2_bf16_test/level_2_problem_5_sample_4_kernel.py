import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused conv transpose, subtract, and tanh kernel
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_sub_tanh_kernel(
    const float* input, const float* weight, const float* bias,
    float* output,
    int input_channels, int input_height, int input_width,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int output_padding_h, int output_padding_w,
    int output_channels, int output_height, int output_width,
    int output_stride_c, int output_stride_h, int output_stride_w,
    int weight_stride_c, int weight_stride_h, int weight_stride_w,
    int bias_stride_c
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= output_channels * output_height * output_width) return;

    int c_out = index / (output_height * output_width);
    int remainder = index % (output_height * output_width);
    int h_out = remainder / output_width;
    int w_out = remainder % output_width;

    int input_h_start = h_out * stride_h - padding_h;
    int input_w_start = w_out * stride_w - padding_w;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        int input_h = input_h_start + kh;
        if (input_h >= 0 && input_h < input_height) {
            for (int kw = 0; kw < kernel_w; ++kw) {
                int input_w = input_w_start + kw;
                if (input_w >= 0 && input_w < input_width) {
                    int input_idx = (input_h * input_width + input_w) * input_channels;
                    for (int c_in = 0; c_in < input_channels; ++c_in) {
                        sum += input[input_idx + c_in] * weight[c_in * weight_stride_c + kh * weight_stride_h + kw];
                    }
                }
            }
        }
    }

    int output_idx = c_out * output_stride_c + h_out * output_stride_h + w_out * output_stride_w;
    output[output_idx] = fmaxf(-1.0f, fminf(tanhf(sum - bias[c_out]), 1.0f));
}

torch::Tensor fused_conv_transpose_sub_tanh_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w
) {
    int input_channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);

    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);

    int output_channels = weight.size(0);
    int output_height = (input_height + 2 * padding_h - kernel_h + output_padding_h) / stride_h + 1;
    int output_width = (input_width + 2 * padding_w - kernel_w + output_padding_w) / stride_w + 1;

    auto output = torch::empty({input.size(0), output_channels, output_height, output_width}, input.options());

    int total_elements = output_channels * output_height * output_width;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_transpose_sub_tanh_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.data_ptr<float>(),
        input_channels,
        input_height,
        input_width,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        output_padding_h,
        output_padding_w,
        output_channels,
        output_height,
        output_width,
        output.stride(1),
        output.stride(2),
        output.stride(3),
        weight.stride(0),
        weight.stride(2),
        weight.stride(3),
        bias.stride(0)
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_sub_tanh_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w
);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_sub_tanh_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape, stride=2, padding=1, output_padding=1):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return fused_ops.fused_conv_transpose_sub_tanh_cuda(
            x,
            self.conv_transpose.weight,
            self.bias,
            self.conv_transpose.stride[0],
            self.conv_transpose.stride[1],
            self.conv_transpose.padding[0],
            self.conv_transpose.padding[1],
            self.conv_transpose.output_padding[0],
            self.conv_transpose.output_padding[1]
        )