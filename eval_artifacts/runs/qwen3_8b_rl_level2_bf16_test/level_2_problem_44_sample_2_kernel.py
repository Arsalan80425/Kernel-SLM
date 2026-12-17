import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + scaling + two GMPs
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_gmp_kernel(
    const float* input, float* output,
    int N, int C, int H_in, int W_in,
    int H_out, int W_out,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int output_padding_h, int output_padding_w,
    float multiplier
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_pairs = N * C;
    if (idx >= total_pairs) return;

    int n = idx / C;
    int c = idx % C;

    // Calculate output spatial dimensions
    int H_out_total = H_out + output_padding_h;
    int W_out_total = W_out + output_padding_w;

    // ConvTranspose2d parameters
    int output_h_start = n * stride_h * H_out_total - padding_h;
    int output_w_start = n * stride_w * W_out_total - padding_w;

    // Initialize sum
    float sum = 0.0f;

    // Loop over output spatial dimensions
    for (int h_out = 0; h_out < H_out_total; h_out++) {
        for (int w_out = 0; w_out < W_out_total; w_out++) {
            // Calculate input window
            int h_in_start = h_out * stride_h - padding_h;
            int w_in_start = w_out * stride_w - padding_w;

            // Check window bounds
            int h_in_end = h_in_start + kernel_h;
            int w_in_end = w_in_start + kernel_w;

            // Clamp window to input bounds
            h_in_start = max(0, h_in_start);
            w_in_start = max(0, w_in_start);
            h_in_end = min(h_in_end, H_in);
            w_in_end = min(w_in_end, W_in);

            // Compute valid elements in window
            int valid_h = h_in_end - h_in_start;
            int valid_w = w_in_end - w_in_start;

            // Add valid elements
            for (int i = h_in_start; i < h_in_end; i++) {
                for (int j = w_in_start; j < w_in_end; j++) {
                    int input_idx = n * C * H_in * W_in +
                                  c * H_in * W_in +
                                  i * W_in +
                                  j;
                    sum += input[input_idx];
                }
            }
        }
    }

    // Apply scaling and final average
    output[idx] = sum * multiplier / (H_out * W_out);
}

torch::Tensor fused_conv_transpose_gmp_cuda(
    torch::Tensor input,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int output_padding_h, int output_padding_w,
    float multiplier
) {
    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    // Calculate output spatial dimensions
    int H_out = (H_in + 2 * padding_h - kernel_h) / stride_h + output_padding_h;
    int W_out = (W_in + 2 * padding_w - kernel_w) / stride_w + output_padding_w;

    auto output = torch::empty({N, C, 1, 1}, input.options());

    int total_pairs = N * C;
    int block_size = 256;
    int grid_size = (total_pairs + block_size - 1) / block_size;

    fused_conv_transpose_gmp_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H_in, W_in,
        H_out, W_out,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        output_padding_h, output_padding_w,
        multiplier
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_gmp_cuda(
    torch::Tensor input,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int output_padding_h, int output_padding_w,
    float multiplier
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_gmp_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, multiplier):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.multiplier = multiplier

    def forward(self, x):
        return fused_ops.fused_conv_transpose_gmp_cuda(
            x,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.kernel_size[1],
            self.conv_transpose.stride[0],
            self.conv_transpose.stride[1],
            self.conv_transpose.padding[0],
            self.conv_transpose.padding[1],
            self.conv_transpose.output_padding[0],
            self.conv_transpose.output_padding[1],
            self.multiplier
        )