import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + bias + tanh
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_bias_tanh_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int input_batch,
    int input_channels,
    int input_height,
    int input_width,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w,
    int output_channels,
    int output_height,
    int output_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= input_batch * output_channels * output_height * output_width) return;

    int batch = idx / (output_channels * output_height * output_width);
    int rem = idx % (output_channels * output_height * output_width);
    int channel = rem / (output_height * output_width);
    rem %= (output_height * output_width);
    int output_h = rem / output_width;
    int output_w = rem % output_width;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        int input_h = output_h * stride_h - kh - padding_h;
        if (input_h < 0 || input_h >= input_height) continue;
        for (int kw = 0; kw < kernel_w; ++kw) {
            int input_w = output_w * stride_w - kw - padding_w;
            if (input_w < 0 || input_w >= input_width) continue;
            int input_idx = batch * input_channels * input_height * input_width +
                            channel * input_height * input_width +
                            input_h * input_width +
                            input_w;
            sum += input[input_idx] * weight[channel * kernel_h * kernel_w + kh * kernel_w + kw];
        }
    }

    sum += bias[channel];
    output[idx] = tanhf(sum);
}

torch::Tensor fused_conv_transpose_bias_tanh_cuda(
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
    auto input_sizes = input.sizes();
    auto weight_sizes = weight.sizes();
    auto bias_sizes = bias.sizes();

    int input_batch = input_sizes[0];
    int input_channels = input_sizes[1];
    int input_height = input_sizes[2];
    int input_width = input_sizes[3];

    int kernel_h = weight_sizes[2];
    int kernel_w = weight_sizes[3];
    int output_channels = weight_sizes[0];

    int output_height = (input_height + 2 * padding_h - kernel_h) / stride_h + output_padding_h + 1;
    int output_width = (input_width + 2 * padding_w - kernel_w) / stride_w + output_padding_w + 1;

    auto output = torch::empty({input_batch, output_channels, output_height, output_width}, input.options());

    int total_elements = input_batch * output_channels * output_height * output_width;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_transpose_bias_tanh_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        input_batch,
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
        output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_bias_tanh_cuda(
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

# Load the CUDA extension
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
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        kernel_size = self.conv_transpose.kernel_size
        stride_h = self.conv_transpose.stride[0]
        stride_w = self.conv_transpose.stride[1]
        padding_h = self.conv_transpose.padding[0]
        padding_w = self.conv_transpose.padding[1]
        output_padding_h = self.conv_transpose.output_padding[0]
        output_padding_w = self.conv_transpose.output_padding[1]

        return fused_ops.fused_conv_transpose_bias_tanh_cuda(
            x,
            self.conv_transpose.weight,
            self.bias,
            stride_h,
            stride_w,
            padding_h,
            padding_w,
            output_padding_h,
            output_padding_w
        )