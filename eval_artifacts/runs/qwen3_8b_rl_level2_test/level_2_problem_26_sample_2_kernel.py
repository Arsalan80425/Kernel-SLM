import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d, add, and HardSwish
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_conv_transpose_add_hardswish_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    int input_d, int input_h, int input_w,
    int output_d, int output_h, int output_w
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch_size * out_channels * output_d * output_h * output_w) return;

    int n = index / (out_channels * output_d * output_h * output_w);
    int c_out = (index / (output_d * output_h * output_w)) % out_channels;
    int d = (index / (output_h * output_w)) % output_d;
    int h = (index / output_w) % output_h;
    int w = index % output_w;

    int start_d = d * stride_d - padding_d;
    int start_h = h * stride_h - padding_h;
    int start_w = w * stride_w - padding_w;

    float sum = 0.0f;

    for (int kd = 0; kd < kernel_d; ++kd) {
        int id = start_d + kd;
        if (id < 0 || id >= input_d) continue;

        for (int kh = 0; kh < kernel_h; ++kh) {
            int ih = start_h + kh;
            if (ih < 0 || ih >= input_h) continue;

            for (int kw = 0; kw < kernel_w; ++kw) {
                int iw = start_w + kw;
                if (iw < 0 || iw >= input_w) continue;

                int in_idx = n * in_channels * input_d * input_h * input_w +
                             ((c_out / (out_channels / in_channels)) % in_channels) * input_d * input_h * input_w +
                             id * input_h * input_w +
                             ih * input_w +
                             iw;
                sum += weight[(c_out % (out_channels / in_channels)) * kernel_d * kernel_h * kernel_w +
                              kd * kernel_h * kernel_w +
                              kh * kernel_w +
                              kw] * input[in_idx];
            }
        }
    }

    sum += bias[c_out];
    float hardswish = fmaxf(0.0f, fminf(fmaxf(sum + 3.0f, 0.0f), 6.0f) / 6.0f) * sum;
    output[index] = hardswish;
}

torch::Tensor fused_conv_transpose_add_hardswish_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int out_channels = bias.size(0);
    int input_d = input.size(2);
    int input_h = input.size(3);
    int input_w = input.size(4);

    int output_d = (input_d - 1) * stride_d - 2 * padding_d + kernel_d + output_padding_d;
    int output_h = (input_h - 1) * stride_h - 2 * padding_h + kernel_h + output_padding_h;
    int output_w = (input_w - 1) * stride_w - 2 * padding_w + kernel_w + output_padding_w;

    auto output = torch::empty({batch_size, out_channels, output_d, output_h, output_w}, input.options());

    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_transpose_add_hardswish_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        output_padding_d, output_padding_h, output_padding_w,
        input_d, input_h, input_w,
        output_d, output_h, output_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_add_hardswish_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_add_hardswish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        kernel_size = self.conv_transpose.kernel_size
        stride = self.conv_transpose.stride
        padding = self.conv_transpose.padding
        output_padding = self.conv_transpose.output_padding

        return fused_ops.fused_conv_transpose_add_hardswish_cuda(
            x,
            self.conv_transpose.weight,
            self.bias,
            kernel_size[0], kernel_size[1], kernel_size[2],
            stride[0], stride[1], stride[2],
            padding[0], padding[1], padding[2],
            output_padding[0], output_padding[1], output_padding[2]
        )