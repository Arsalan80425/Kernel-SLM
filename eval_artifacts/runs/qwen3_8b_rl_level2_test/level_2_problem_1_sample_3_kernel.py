import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused ConvTranspose + ReLU + AddBias
source = """
#include <torch/extension.h>

__global__ void fused_conv_relu_add_bias_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int input_channels, int input_height, int input_width,
    int kernel_size, int stride, int padding, int output_channels,
    int output_height, int output_width
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= output_channels * output_height * output_width) return;

    int c_out = index / (output_height * output_width);
    int remainder = index % (output_height * output_width);
    int h_out = remainder / output_width;
    int w_out = remainder % output_width;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in = h_out * stride - padding + kh;
        if (h_in < 0 || h_in >= input_height) continue;
        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_in = w_out * stride - padding + kw;
            if (w_in < 0 || w_in >= input_width) continue;
            int input_idx = (c_out * input_channels * input_height * input_width) +
                           (h_in * input_channels * input_width) +
                           (w_in * input_channels) +
                           (kh * kernel_size) + kw;
            sum += input[input_idx] * weight[(kh * kernel_size) + kw];
        }
    }
    output[index] = fmaxf(sum, 0.0f) + bias[c_out];
}

torch::Tensor fused_conv_relu_add_bias_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding
) {
    int input_channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);
    int output_channels = weight.size(0);
    int output_height = (input_height + 2 * padding - kernel_size) / stride + 1;
    int output_width = (input_width + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({input.size(0), output_channels, output_height, output_width}, input.options());

    int total_elements = output_channels * output_height * output_width;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_relu_add_bias_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input_channels, input_height, input_width,
        kernel_size, stride, padding,
        output_channels, output_height, output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_relu_add_bias_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding
);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_relu_add_bias_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        kernel_size = self.conv.kernel_size[0]
        stride = self.conv.stride[0]
        padding = self.conv.padding[0]
        return fused_ops.fused_conv_relu_add_bias_cuda(
            x, self.conv.weight, self.bias, kernel_size, stride, padding
        )