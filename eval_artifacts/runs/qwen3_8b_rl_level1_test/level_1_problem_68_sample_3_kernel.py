```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused ConvTranspose3d kernel
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(const float* input, float* output, 
    int N, int C, int D_in, int W_in, int H_in, int C_out, int D_out, int W_out, int H_out,
    int kernel_depth, int kernel_width, int kernel_height, 
    int stride_depth, int stride_width, int stride_height,
    int padding_depth, int padding_width, int padding_height,
    int output_padding_depth, int output_padding_width, int output_padding_height) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * W_out * H_out) return;

    // Decompose index into 5D output dimensions
    int n = idx / (C_out * D_out * W_out * H_out);
    int remainder = idx % (C_out * D_out * W_out * H_out);
    int c_out = remainder / (D_out * W_out * H_out);
    remainder %= (D_out * W_out * H_out);
    int d_out = remainder / (W_out * H_out);
    remainder %= (W_out * H_out);
    int w_out = remainder / H_out;
    int h_out = remainder % H_out;

    // Calculate input indices
    int d_in_start = (d_out - 1) * stride_depth - padding_depth;
    int w_in_start = (w_out - 1) * stride_width - padding_width;
    int h_in_start = (h_out - 1) * stride_height - padding_height;

    // Apply kernel size
    int d_in_end = d_in_start + kernel_depth;
    int w_in_end = w_in_start + kernel_width;
    int h_in_end = h_in_start + kernel_height;

    // Clamp to valid input range
    d_in_start = max(d_in_start, 0);
    w_in_start = max(w_in_start, 0);
    h_in_start = max(h_in_start, 0);
    d_in_end = min(d_in_end, D_in);
    w_in_end = min(w_in_end, W_in);
    h_in_end = min(h_in_end, H_in);

    // Calculate sum
    float sum = 0.0f;
    for (int d = d_in_start; d < d_in_end; ++d) {
        for (int w = w_in_start; w < w_in_end; ++w) {
            for (int h = h_in_start; h < h_in_end; ++h) {
                int input_idx = n * C * D_in * W_in * H_in +
                              c_out * C_out * D_in * W_in * H_in / C_out +
                              d * W_in * H_in +
                              w * H_in +
                              h;
                sum += input[input_idx];
            }
        }
    }

    // Apply output padding
    int output_depth = d_out + output_padding_depth;
    int output_width = w_out + output_padding_width;
    int output_height = h_out + output_padding_height;

    // Calculate final output index
    int output_idx = n * C_out * D_out * W_out * H_out +
                     c_out * D_out * W_out * H_out +
                     output_depth * W_out * H_out +
                     output_width * H_out +
                     output_height;
    output[output_idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(torch::Tensor input, int out_channels, 
    std::vector<int64_t> kernel_size, std::vector<int64_t> stride, 
    std::vector<int64_t> padding, std::vector<int64_t> output_padding, 
    int groups, bool bias) {
    
    // Get input dimensions
    int N = input.size(0);
    int C = input.size(1);
    int D_in = input.size(2);
    int W_in = input.size(3);
    int H_in = input.size(4);

    // Calculate output dimensions
    int kernel_depth = kernel_size[0];
    int kernel_width = kernel_size[1];
    int kernel_height = kernel_size[2];
    int stride_depth = stride[0];
    int stride_width = stride[1];
    int stride_height = stride[2];
    int padding_depth = padding[0];
    int padding_width = padding[1];
    int padding_height = padding[2];
    int output_padding_depth = output_padding[0];
    int output_padding_width = output_padding[1];
    int output_padding_height = output_padding[2];

    // Output dimensions calculation
    int D_out = (D_in - 1) * stride_depth + kernel_depth - 2 * padding_depth + output_padding_depth;
    int W_out = (W_in - 1) * stride_width + kernel_width - 2 * padding_width + output_padding_width;
    int H_out = (H_in - 1) * stride_height + kernel_height - 2 * padding_height + output_padding_height;

    // Create output tensor
    auto output = torch::empty({N, out_channels, D_out, W_out, H_out}, input.options());

    // Launch kernel
    int total_elements = N * out_channels * D_out * W_out * H_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D_in, W_in, H_in,
        out_channels, D_out, W_out, H_out,
        kernel_depth, kernel_width, kernel_height,
        stride_depth, stride_width, stride_height,
        padding_depth, padding_width, padding_height,
        output_padding_depth, output_padding_width, output_padding_height
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, int out_channels, 
    std::vector<int64_t> kernel_size, std::vector<int64_t> stride, 
    std::vector<int64_t> padding, std::vector<int64_t> output_padding, 
    int groups, bool bias);
"""

# Load the CUDA extension
conv_transpose3d_cuda = load_inline(
    name='conv_transpose3d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, 
                 stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), 
                 output_padding: tuple = (0, 0,