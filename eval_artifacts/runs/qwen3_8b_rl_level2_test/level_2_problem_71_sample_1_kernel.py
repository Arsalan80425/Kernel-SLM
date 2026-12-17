import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose, division, and LeakyReLU
source = """
#include <torch/extension.h>

__global__ void fused_conv_div_leakyrelu_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int divisor, int negative_slope,
    int batch_size, int in_channels, int out_channels,
    int input_height, int input_width, int kernel_size,
    int stride, int padding, int output_height, int output_width,
    int total_output_elements) {

    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= total_output_elements) return;

    // Calculate output indices
    int n = index / (out_channels * output_height * output_width);
    int remainder = index % (out_channels * output_height * output_width);
    int c_out = remainder / (output_height * output_width);
    remainder %= (output_height * output_width);
    int h_out = remainder / output_width;
    int w_out = remainder % output_width;

    // Calculate input window coordinates
    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;

    float sum = 0.0f;

    // Loop over kernel window
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in = h_start + kh;
        if (h_in < 0 || h_in >= input_height) continue;

        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_in = w_start + kw;
            if (w_in < 0 || w_in >= input_width) continue;

            // Calculate input channel index
            int c_in = (n + c_out) % in_channels;

            // Calculate weight offset
            int weight_offset = c_in * out_channels + c_out;
            weight_offset = weight_offset * kernel_size * kernel_size;

            // Calculate input offset
            int input_offset = n * in_channels * input_height * input_width +
                              c_in * input_height * input_width +
                              h_in * input_width +
                              w_in;

            // Calculate weight offset for this window position
            weight_offset += (kh * kernel_size + kw);

            // Read input and weight values
            float val = input[input_offset];
            float w = weight[weight_offset];

            // Apply weight and bias
            sum += val * w;
        }
    }

    // Apply bias and activation
    sum += bias[c_out];
    sum /= divisor;
    output[index] = (sum > 0.0f) ? sum : sum * negative_slope;
}

torch::Tensor fused_conv_div_leakyrelu_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int divisor, float negative_slope, int kernel_size, int stride, int padding) {

    // Get input dimensions
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);

    // Calculate output dimensions
    int output_height = (input_height + 2 * padding - kernel_size) / stride + 1;
    int output_width = (input_width + 2 * padding - kernel_size) / stride + 1;
    int out_channels = weight.size(0);

    // Create output tensor
    auto output = torch::empty({batch_size, out_channels, output_height, output_width}, input.options());

    // Determine grid and block sizes
    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    // Launch kernel
    fused_conv_div_leakyrelu_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
        output.data_ptr<float>(), divisor, negative_slope,
        batch_size, in_channels, out_channels,
        input_height, input_width, kernel_size,
        stride, padding, output_height, output_width,
        total_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_div_leakyrelu_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int divisor, float negative_slope, int kernel_size, int stride, int padding);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_div_leakyrelu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, divisor):
        super().__init__()
        self.conv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size)
        self.divisor = divisor

    def forward(self, x):
        return fused_ops.fused_conv_div_leakyrelu_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.divisor,
            self.conv.negative_slope,
            self.conv.kernel_size[0],
            self.conv.stride[0],
            self.conv.padding[0]
        )