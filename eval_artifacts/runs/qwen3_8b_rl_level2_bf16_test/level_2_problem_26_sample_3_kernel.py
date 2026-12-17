import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d + Add + HardSwish
source = """
#include <torch/extension.h>

__global__ void fused_conv_add_hardswish_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int input_channels,
    int input_depth, int input_height, int input_width,
    int output_channels, int output_depth, int output_height, int output_width,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = output_channels * output_depth * output_height * output_width;
    if (index >= total_elements) return;

    int out_c = index / (output_depth * output_height * output_width);
    int rem = index % (output_depth * output_height * output_width);
    int out_d = rem / (output_height * output_width);
    rem %= (output_height * output_width);
    int out_h = rem / output_width;
    int out_w = rem % output_width;

    int start_d = out_d * stride_d - padding_d;
    int start_h = out_h * stride_h - padding_h;
    int start_w = out_w * stride_w - padding_w;

    float sum = 0.0f;

    for (int kd = 0; kd < kernel_d; ++kd) {
        int in_d = start_d + kd;
        if (in_d < 0 || in_d >= input_depth) continue;

        for (int kh = 0; kh < kernel_h; ++kh) {
            int in_h = start_h + kh;
            if (in_h < 0 || in_h >= input_height) continue;

            for (int kw = 0; kw < kernel_w; ++kw) {
                int in_w = start_w + kw;
                if (in_w < 0 || in_w >= input_width) continue;

                int in_idx = in_d * input_channels * input_height * input_width +
                             in_c * input_height * input_width +
                             in_h * input_width +
                             in_w;
                sum += input[in_idx];
            }
        }
    }

    sum += bias[out_c];

    float hardswish = sum * (sum + 3.0f) / 6.0f;
    output[index] = hardswish;
}

torch::Tensor fused_conv_add_hardswish_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int input_channels,
    int input_depth, int input_height, int input_width,
    int output_channels, int output_depth, int output_height, int output_width,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w
) {
    auto output = torch::empty({input.size(0), output_channels, output_depth, output_height, output_width}, input.options());

    int64_t num_blocks = output.numel() / 256 + (output.numel() % 256 != 0);
    fused_conv_add_hardswish_kernel<<<num_blocks, 256>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        input_channels,
        input_depth, input_height, input_width,
        output_channels, output_depth, output_height, output_width,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        output_padding_d, output_padding_h, output_padding_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_add_hardswish_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int input_channels,
    int input_depth, int input_height, int input_width,
    int output_channels, int output_depth, int output_height, int output_width,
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
    functions=['fused_conv_add_hardswish_cuda'],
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

        input_channels = self.conv_transpose.in_channels
        input_depth, input_height, input_width = x.size()[2:]
        output_channels = self.conv_transpose.out_channels
        output_depth = x.size(2) + 2 * padding[0] - kernel_size[0] + output_padding[0]
        output_height = x.size(3) + 2 * padding[1] - kernel_size[1] + output_padding[1]
        output_width = x.size(4) + 2 * padding[2] - kernel_size[2] + output_padding[2]

        return fused_ops.fused_conv_add_hardswish_cuda(
            x,
            self.conv_transpose.weight,
            self.bias,
            input_channels,
            input_depth, input_height, input_width,
            output_channels, output_depth, output_height, output_width,
            kernel_size[0], kernel_size[1], kernel_size[2],
            stride[0], stride[1], stride[2],
            padding[0], padding[1], padding[2],
            output_padding[0], output_padding[1], output_padding[2]
        )