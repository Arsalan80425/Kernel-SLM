import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + Multiply + Global Average Pooling
source = """
#include <torch/extension.h>

__global__ void conv_transpose_multiply_gavg_kernel(
    const float* input, float* output,
    int N, int C, int H, int W,
    int kernel_size, int stride, int padding, int output_padding,
    int C_out, int H_out, int W_out,
    float multiplier
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out) return;

    int n = idx / C_out;
    int c_out = idx % C_out;

    // Compute output spatial dimensions
    int h_out = blockIdx.y;
    int w_out = blockIdx.z;

    // Calculate input spatial dimensions
    int h_in = (h_out - output_padding) * stride - padding;
    int w_in = (w_out - output_padding) * stride - padding;

    // Calculate input channel indices
    int c_in_start = c_out * (kernel_size * kernel_size) / C_out;
    int c_in_end = c_in_start + (C_out / C) * (kernel_size * kernel_size) / C_out;

    float sum = 0.0f;

    for (int c_in = c_in_start; c_in < c_in_end; ++c_in) {
        for (int i = 0; i < kernel_size; ++i) {
            for (int j = 0; j < kernel_size; ++j) {
                int h_in_start = h_out * stride - output_padding - i;
                int w_in_start = w_out * stride - output_padding - j;

                if (h_in_start >= 0 && h_in_start < H && w_in_start >= 0 && w_in_start < W) {
                    sum += input[n * C * H * W + c_in * H * W + h_in_start * W + w_in_start] * multiplier;
                }
            }
        }
    }

    output[idx] = sum / (kernel_size * kernel_size);
}

torch::Tensor conv_transpose_multiply_gavg_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int C_out,
    float multiplier
) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int H_out = (H + 2 * padding - output_padding) / stride + 1;
    int W_out = (W + 2 * padding - output_padding) / stride + 1;

    auto output = torch::empty({N, C_out, 1, 1}, input.options());

    int total_elements = N * C_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    dim3 grid(grid_size, H_out, W_out);
    dim3 block(block_size);

    conv_transpose_multiply_gavg_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W,
        kernel_size, stride, padding, output_padding,
        C_out, H_out, W_out,
        multiplier
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_multiply_gavg_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int output_padding, int C_out, float multiplier);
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
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0],
            self.conv_transpose.output_padding[0],
            self.conv_transpose.out_channels,
            self.multiplier
        )