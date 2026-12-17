import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused ConvTranspose2d + bias + clamp + scaling operations
source = """
#include <torch/extension.h>

__global__ void conv_transpose_bias_clamp_scale_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int batch_size, int in_channels, int out_channels,
    int input_height, int input_width, int output_height, int output_width,
    int kernel_size, int stride, int padding, int output_padding) {

    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * output_height * output_width;
    if (index >= total_elements) return;

    // Calculate output dimensions
    int n = index / (out_channels * output_height * output_width);
    int c = (index / (output_height * output_width)) % out_channels;
    int h = (index / output_width) % output_height;
    int w = index % output_width;

    // Calculate input window bounds
    int h_start = h * stride - padding;
    int w_start = w * stride - padding;

    float sum = 0.0f;

    // Iterate over input kernel positions
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_input = h_start + kh;
        if (h_input < 0 || h_input >= input_height) continue;

        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_input = w_start + kw;
            if (w_input < 0 || w_input >= input_width) continue;

            // Calculate input channel index
            int c_input = c % in_channels;
            int offset = (n * in_channels + c_input) * input_height * input_width + h_input * input_width + w_input;
            sum += input[offset] * weight[(c * in_channels + c_input) * kernel_size * kernel_size + kh * kernel_size + kw];
        }
    }

    // Apply operations
    float val = sum + bias[c];
    val = fmaxf(0.0f, fminf(1.0f, val));
    val = val * scaling_factor;
    val = fmaxf(0.0f, fminf(1.0f, val));
    val = val / scaling_factor;

    // Write output
    int output_offset = n * out_channels * output_height * output_width + c * output_height * output_width + h * output_width + w;
    output[output_offset] = val;
}

torch::Tensor conv_transpose_bias_clamp_scale_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding, int output_padding,
    float scaling_factor) {

    // Calculate output dimensions
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);
    int output_height = (input_height + 2 * padding - output_padding) / stride + output_padding;
    int output_width = (input_width + 2 * padding - output_padding) / stride + output_padding;

    auto output = torch::empty({batch_size, weight.size(0), output_height, output_width}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    // Launch kernel
    conv_transpose_bias_clamp_scale_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size, in_channels, weight.size(0),
        input_height, input_width, output_height, output_width,
        kernel_size, stride, padding, output_padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_bias_clamp_scale_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding, int output_padding,
    float scaling_factor);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_bias_clamp_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape, scaling_factor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return conv_ext.conv_transpose_bias_clamp_scale_cuda(
            x, 
            self.conv_transpose.weight, 
            self.bias, 
            self.conv_transpose.kernel_size[0], 
            self.conv_transpose.stride[0], 
            self.conv_transpose.padding[0], 
            self.conv_transpose.output_padding[0],
            self.scaling_factor
        )