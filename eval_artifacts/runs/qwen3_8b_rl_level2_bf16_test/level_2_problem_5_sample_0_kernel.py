import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + bias + tanh
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_bias_tanh_kernel(
    const float* input,
    const float* bias,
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
    int kernel_area,
    int input_stride_b,
    int input_stride_c,
    int input_stride_h,
    int input_stride_w,
    int output_stride_b,
    int output_stride_c,
    int output_stride_h,
    int output_stride_w
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= output_batch * output_channels * output_height * output_width) return;

    int output_idx = index;
    int output_batch = output_idx / (output_channels * output_height * output_width);
    int output_idx_in = output_idx % (output_channels * output_height * output_width);
    int output_c = output_idx_in / (output_height * output_width);
    int output_idx_in_2 = output_idx_in % (output_height * output_width);
    int output_h = output_idx_in_2 / output_width;
    int output_w = output_idx_in_2 % output_width;

    int output_start_h = output_h * stride - padding;
    int output_start_w = output_w * stride - padding;

    float sum = 0.0f;

    for (int kh = 0; kh < kernel_size; ++kh) {
        int input_h = output_start_h + kh;
        if (input_h < 0 || input_h >= input_height) continue;

        for (int kw = 0; kw < kernel_size; ++kw) {
            int input_w = output_start_w + kw;
            if (input_w < 0 || input_w >= input_width) continue;

            int input_idx = output_batch * input_stride_b + output_c * input_stride_c + input_h * input_stride_h + input_w * input_stride_w;
            sum += input[input_idx];
        }
    }

    sum /= kernel_area;
    sum -= bias[output_c];
    output[index] = tanhf(sum);
}

torch::Tensor fused_conv_transpose_bias_tanh_cuda(
    torch::Tensor input,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int input_channels,
    int output_channels,
    int input_height,
    int input_width,
    int output_height,
    int output_width
) {
    auto output = torch::empty({input.size(0), output_channels, output_height, output_width}, input.options());

    int kernel_area = kernel_size * kernel_size;
    int input_stride_b = input.stride(0);
    int input_stride_c = input.stride(1);
    int input_stride_h = input.stride(2);
    int input_stride_w = input.stride(3);
    int output_stride_b = output.stride(0);
    int output_stride_c = output.stride(1);
    int output_stride_h = output.stride(2);
    int output_stride_w = output.stride(3);

    int num_blocks = (output.numel() + 255) / 256;
    fused_conv_transpose_bias_tanh_kernel<<<num_blocks, 256>>>(
        input.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input.size(0),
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
        kernel_area,
        input_stride_b,
        input_stride_c,
        input_stride_h,
        input_stride_w,
        output_stride_b,
        output_stride_c,
        output_stride_h,
        output_stride_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_bias_tanh_cuda(
    torch::Tensor input,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int input_channels,
    int output_channels,
    int input_height,
    int input_width,
    int output_height,
    int output_width
);
"""

# Compile and load CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_bias_tanh_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape, stride=2, padding=1, output_padding=1):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding
        )
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        kernel_size = self.conv_transpose.kernel_size[0]
        stride = self.conv_transpose.stride[0]
        padding = self.conv_transpose.padding[0]
        output_padding = self.conv_transpose.output_padding[0]
        input_channels = self.conv_transpose.in_channels
        output_channels = self.conv_transpose.out_channels
        input_height = x.size(2)
        input_width = x.size(3)
        output_height = self.conv_transpose.output_size[0]
        output_width = self.conv_transpose.output_size[1]

        return fused_ops.fused_conv_transpose_bias_tanh_cuda(
            x,
            self.bias,
            kernel_size,
            stride,
            padding,
            output_padding,
            input_channels,
            output_channels,
            input_height,
            input_width,
            output_height,
            output_width
        )