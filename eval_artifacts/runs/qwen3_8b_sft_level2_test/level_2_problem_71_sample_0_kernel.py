import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv2d + Div + LeakyReLU
source = """
#include <torch/extension.h>

__global__ void fused_conv_div_leaky_relu_kernel(
    const float* input, const float* weight, const float* bias,
    int divisor, int out_channels, int height_out, int width_out,
    int kernel_size, int stride, int padding,
    int input_channels, int input_height, int input_width,
    float* output
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= out_channels * height_out * width_out) return;

    int n = idx / (height_out * width_out);
    int c_out = (idx / height_out) % out_channels;
    int h_out = idx % height_out;
    int w_out = idx % width_out;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int h_in = h_out * stride - padding + kh;
            int w_in = w_out * stride - padding + kw;
            if (h_in >= 0 && h_in < input_height && w_in >= 0 && w_in < input_width) {
                for (int c_in = 0; c_in < input_channels; ++c_in) {
                    int input_idx = n * input_channels * input_height * input_width +
                                    c_in * input_height * input_width +
                                    h_in * input_width +
                                    w_in;
                    sum += input[input_idx] * weight[c_out * input_channels * kernel_size * kernel_size +
                                                     c_in * kernel_size * kernel_size +
                                                     kh * kernel_size +
                                                     kw];
                }
            }
        }
    }

    float val = sum + bias[c_out];
    val /= divisor;
    val = val > 0 ? val : 0.01f * val;
    output[idx] = val;
}

torch::Tensor fused_conv_div_leaky_relu_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int divisor, int kernel_size, int stride, int padding
) {
    int input_channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);
    int batch_size = input.size(0);
    int out_channels = weight.size(0);
    int height_out = (input_height + 2 * padding - kernel_size) / stride + 1;
    int width_out = (input_width + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({batch_size, out_channels, height_out, width_out}, input.options());
    int total_elements = output.numel();

    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_div_leaky_relu_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        divisor,
        out_channels,
        height_out,
        width_out,
        kernel_size,
        stride,
        padding,
        input_channels,
        input_height,
        input_width,
        output.mutable_data_ptr<float>()
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_div_leaky_relu_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int divisor, int kernel_size, int stride, int padding
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_div_leaky_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, divisor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.divisor = divisor

    def forward(self, x):
        return fused_ops.fused_conv_div_leaky_relu_cuda(
            x, self.conv.weight, self.conv.bias,
            self.divisor, self.conv.kernel_size[0], self.conv.stride[0], self.conv.padding[0]
        )