import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused Conv + ReLU + HardSwish CUDA kernel
source = """
#include <torch/extension.h>

__global__ void fused_conv_relu_hardswish_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int batch_size, int in_channels, int out_channels,
    int height, int width, int kernel_size, int stride, int padding
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * height * width) return;

    // Calculate output indices
    int b = idx / (out_channels * height * width);
    int remaining = idx % (out_channels * height * width);
    int c_out = remaining / (height * width);
    remaining %= (height * width);
    int h_out = remaining / width;
    int w_out = remaining % width;

    // Calculate input window
    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int h_in = h_start + kh;
            int w_in = w_start + kw;
            if (h_in >= 0 && h_in < height && w_in >= 0 && w_in < width) {
                int input_idx = b * in_channels * height * width +
                                c_out * height * width +
                                h_in * width +
                                w_in;
                sum += input[input_idx];
            }
        }
    }

    // Apply bias and weight
    sum = sum * weight[c_out] + bias[c_out];

    // Apply ReLU and HardSwish
    float relu = fmaxf(0.0f, sum);
    float hardswish = relu * fminf(fmaxf((relu + 3.0f) / 6.0f, 0.0f), 1.0f);

    output[idx] = hardswish;
}

torch::Tensor fused_conv_relu_hardswish_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int height = input.size(2);
    int width = input.size(3);
    int out_channels = weight.size(0);

    auto output = torch::empty({batch_size, out_channels, height, width}, input.options());

    int total_elements = batch_size * out_channels * height * width;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_relu_hardswish_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size, in_channels, out_channels,
        height, width, kernel_size, stride, padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_relu_hardswish_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_relu_hardswish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return fused_ops.fused_conv_relu_hardswish_cuda(
            x, self.conv.weight, self.conv.bias,
            self.conv.kernel_size[0], self.conv.stride[0], self.conv.padding[0]
        )