import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d, clamp, and division
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_clamp_div_kernel(
    const float* input,
    float* output,
    int input_channels,
    int input_depth,
    int input_height,
    int input_width,
    int output_channels,
    int output_depth,
    int output_height,
    int output_width,
    int kernel_size,
    int stride,
    int padding,
    float min_value,
    float divisor,
    int batch_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * output_channels * output_depth * output_height * output_width) return;

    // Convert 1D index to 5D output indices
    int n = idx / (output_channels * output_depth * output_height * output_width);
    int remaining = idx % (output_channels * output_depth * output_height * output_width);
    int c = remaining / (output_depth * output_height * output_width);
    remaining %= (output_depth * output_height * output_width);
    int d_out = remaining / (output_height * output_width);
    remaining %= (output_height * output_width);
    int h_out = remaining / output_width;
    int w_out = remaining % output_width;

    // Calculate input indices using ConvTranspose3d formula
    int d_in_start = (d_out - padding) * stride;
    int h_in_start = (h_out - padding) * stride;
    int w_in_start = (w_out - padding) * stride;

    // Compute input window indices
    int d_in_end = d_in_start + kernel_size;
    int h_in_end = h_in_start + kernel_size;
    int w_in_end = w_in_start + kernel_size;

    // Clamp window indices to valid input range
    d_in_start = max(0, d_in_start);
    d_in_end = min(input_depth, d_in_end);
    h_in_start = max(0, h_in_start);
    h_in_end = min(input_height, h_in_end);
    w_in_start = max(0, w_in_start);
    w_in_end = min(input_width, w_in_end);

    float sum = 0.0f;

    // Compute sum of input window
    for (int d = d_in_start; d < d_in_end; ++d) {
        for (int h = h_in_start; h < h_in_end; ++h) {
            for (int w = w_in_start; w < w_in_end; ++w) {
                int input_idx = n * input_channels * input_depth * input_height * input_width +
                               c * input_depth * input_height * input_width +
                               d * input_height * input_width +
                               h * input_width +
                               w;
                sum += input[input_idx];
            }
        }
    }

    // Apply clamp and division
    float val = fmaxf(sum, min_value);
    val /= divisor;
    output[idx] = val;
}

torch::Tensor fused_conv_transpose_clamp_div_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    float min_value,
    float divisor
) {
    // Calculate output dimensions
    int input_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);
    
    int output_depth = (input_depth - 1) * stride + kernel_size - 2 * padding;
    int output_height = (input_height - 1) * stride + kernel_size - 2 * padding;
    int output_width = (input_width - 1) * stride + kernel_size - 2 * padding;
    
    auto output = torch::empty({input.size(0), input_channels, output_depth, output_height, output_width}, input.options());
    
    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_conv_transpose_clamp_div_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input_channels,
        input_depth,
        input_height,
        input_width,
        input_channels,  // output_channels is same as input_channels
        output_depth,
        output_height,
        output_width,
        kernel_size,
        stride,
        padding,
        min_value,
        divisor,
        input.size(0)
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_clamp_div_cuda(torch::Tensor input, int kernel_size, int stride, int padding, float min_value, float divisor);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_clamp_div_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, min_value, divisor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.min_value = min_value
        self.divisor = divisor

    def forward(self, x):
        return fused_ops.fused_conv_transpose_clamp_div_cuda(
            x,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0],
            self.min_value,
            self.divisor
        )