import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + multiply + global average pooling
source = """
#include <torch/extension.h>

__global__ void conv_transpose_multiply_gavg_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N, int C, int H_in, int W_in,
    int C_out, int H_out, int W_out,
    int kernel_size, int stride, int padding, int output_padding,
    float multiplier
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_outputs = N * C_out * H_out * W_out;
    if (idx >= total_outputs) return;

    // Decompose output index
    int n = idx / (C_out * H_out * W_out);
    int rem = idx % (C_out * H_out * W_out);
    int c_out = rem / (H_out * W_out);
    rem %= (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;

    // Calculate input window coordinates
    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;
    int h_end = h_start + kernel_size;
    int w_end = w_start + kernel_size;

    // Apply padding to input window
    h_start = max(0, h_start);
    w_start = max(0, w_start);
    h_end = min(H_in, h_end);
    w_end = min(W_in, w_end);

    // Calculate input window size
    int h_in = h_end - h_start;
    int w_in = w_end - w_start;

    // Compute sum of input window
    float sum = 0.0f;
    for (int i = h_start; i < h_end; ++i) {
        for (int j = w_start; j < w_end; ++j) {
            int idx_in = n * C * H_in * W_in + c_out * H_in * W_in + i * W_in + j;
            sum += input[idx_in];
        }
    }

    // Apply multiplier and store
    output[idx] = (sum / (h_in * w_in)) * multiplier;
}

torch::Tensor conv_transpose_multiply_gavg_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding,
    int output_padding,
    float multiplier
) {
    // Get input dimensions
    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    
    // Calculate output dimensions
    int kernel_size = weight.size(2);
    int C_out = weight.size(0);
    int H_out = (H_in + 2 * padding - output_padding) / stride + 1;
    int W_out = (W_in + 2 * padding - output_padding) / stride + 1;

    // Create output tensor
    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());
    
    // Launch kernel
    int total_outputs = N * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_outputs + block_size - 1) / block_size;
    
    conv_transpose_multiply_gavg_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, H_in, W_in,
        C_out, H_out, W_out,
        kernel_size, stride, padding, output_padding,
        multiplier
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_multiply_gavg_cuda(torch::Tensor input, torch::Tensor weight, int stride, int padding, int output_padding, float multiplier);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_multiply_gavg_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, multiplier):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.multiplier = multiplier

    def forward(self, x):
        return conv_ext.conv_transpose_multiply_gavg_cuda(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0],
            self.conv_transpose.output_padding[0],
            self.multiplier
        )