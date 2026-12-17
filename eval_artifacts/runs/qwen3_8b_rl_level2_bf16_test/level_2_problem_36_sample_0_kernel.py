import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + min + sum + GELU + add bias
source = """
#include <torch/extension.h>

__global__ void fused_conv_min_sum_gelu_add_bias_kernel(
    const float* input, const float* weight, const float* bias, float* output,
    int batch_size, int in_channels, int out_channels, int input_h, int input_w,
    int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h,
    int padding_w, int output_padding_h, int output_padding_w
) {
    // Calculate output dimensions
    int output_h = (input_h + 2 * padding_h - kernel_h) / stride_h + output_padding_h;
    int output_w = (input_w + 2 * padding_w - kernel_w) / stride_w + output_padding_w;

    // Determine grid and block dimensions
    int total_elements = batch_size * out_channels * output_w;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    // Compute (n, c, w)
    int n = idx / (out_channels * output_w);
    int remaining = idx % (out_channels * output_w);
    int c = remaining / output_w;
    int w = remaining % output_w;

    // Initialize min_val with a large value
    float min_val = INFINITY;

    // Iterate over all input positions contributing to (n, c, w)
    for (int kh = 0; kh < kernel_h; ++kh) {
        for (int kw = 0; kw < kernel_w; ++kw) {
            // Calculate input window position
            int input_h_start = n * stride_h - padding_h + kh;
            int input_w_start = c * stride_w - padding_w + kw;

            // Check if window is valid
            if (input_h_start >= 0 && input_h_start < input_h &&
                input_w_start >= 0 && input_w_start < input_w) {
                
                // Compute input position
                int input_idx = n * in_channels * input_h * input_w +
                               c * input_h * input_w +
                               input_h_start * input_w +
                               input_w_start;
                
                float val = input[input_idx];
                min_val = fminf(min_val, val);
            }
        }
    }

    // Apply GELU and add bias
    float gelu = 0.5f * min_val * (1.0f + tanhf(0.7978845608f * (min_val + 0.044715f * min_val * min_val * min_val)));
    output[idx] = gelu + bias[0];
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    // Get parameters
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);
    int out_channels = weight.size(0);
    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);
    int stride_h = weight.stride(2);
    int stride_w = weight.stride(3);
    int padding_h = weight.stride(2) - 1;
    int padding_w = weight.stride(3) - 1;
    int output_padding_h = weight.stride(2) - 1;
    int output_padding_w = weight.stride(3) - 1;

    // Calculate output dimensions
    int output_h = (input_h + 2 * padding_h - kernel_h) / stride_h + output_padding_h;
    int output_w = (input_w + 2 * padding_w - kernel_w) / stride_w + output_padding_w;
    
    // Create output tensor
    auto output = torch::empty({batch_size, out_channels, output_h, output_w}, input.options());

    // Launch kernel
    int total_elements = batch_size * out_channels * output_w;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_conv_min_sum_gelu_add_bias_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size, in_channels, out_channels, input_h, input_w,
        kernel_h, kernel_w, stride_h, stride_w, padding_h, padding_w,
        output_padding_h, output_padding_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return fused_ops.fused_ops_cuda(x, self.conv_transpose.weight, self.bias)