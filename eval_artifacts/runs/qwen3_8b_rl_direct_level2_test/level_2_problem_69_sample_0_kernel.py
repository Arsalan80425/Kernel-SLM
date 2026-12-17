import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + HardSwish + ReLU
source = """
#include <torch/extension.h>

__global__ void fused_conv_hardswish_relu_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int batch_size, int in_channels, int out_channels,
    int input_height, int input_width, int kernel_size, int stride, int padding,
    int output_height, int output_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * output_height * output_width) return;

    int b = idx / (out_channels * output_height * output_width);
    int remaining = idx % (out_channels * output_height * output_width);
    int c = remaining / (output_height * output_width);
    remaining %= (output_height * output_width);
    int h = remaining / output_width;
    int w = remaining % output_width;

    float sum = 0.0f;
    for (int i = 0; i < kernel_size; ++i) {
        int input_h = h * stride - padding + i;
        if (input_h < 0 || input_h >= input_height) continue;
        for (int j = 0; j < kernel_size; ++j) {
            int input_w = w * stride - padding + j;
            if (input_w < 0 || input_w >= input_width) continue;
            int input_idx = b * in_channels * input_height * input_width +
                            c * input_height * input_width +
                            input_h * input_width +
                            input_w;
            sum += input[input_idx];
        }
    }

    sum = sum * weight[c] + bias[c];
    float x = sum;
    float hardswish = x * fmaxf(0.0f, fminf(1.0f, x / 6.0f + 0.5f));
    output[idx] = fmaxf(0.0f, hardswish);
}

torch::Tensor fused_conv_hardswish_relu_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);
    int out_channels = weight.size(0);
    int output_height = (input_height + 2 * padding - kernel_size) / stride + 1;
    int output_width = (input_width + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({batch_size, out_channels, output_height, output_width}, input.options());

    int total_elements = batch_size * out_channels * output_height * output_width;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_hardswish_relu_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size, in_channels, out_channels,
        input_height, input_width, kernel_size, stride, padding,
        output_height, output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_hardswish_relu_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_hardswish_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return fused_ops.fused_conv_hardswish_relu_cuda(
            x, self.conv.weight, self.conv.bias,
            self.conv.kernel_size[0], self.conv.stride[0], self.conv.padding[0]
        )