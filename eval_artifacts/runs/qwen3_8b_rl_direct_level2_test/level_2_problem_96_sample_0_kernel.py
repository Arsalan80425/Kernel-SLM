import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d, scaling, MaxPool3d, GlobalAvgPool3d, and Clamp
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_maxpool_avgpool_clamp_kernel(
    const float* input, float* output,
    int N, int C, int D_in, int H_in, int W_in,
    int D_out, int H_out, int W_out,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    float scale,
    int maxpool_kernel_d, int maxpool_kernel_h, int maxpool_kernel_w,
    int maxpool_stride_d, int maxpool_stride_h, int maxpool_stride_w,
    int maxpool_padding_d, int maxpool_padding_h, int maxpool_padding_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * D_out * H_out * W_out;
    if (idx >= total_elements) return;

    // Decompose index into N, C, d_out, h_out, w_out
    int n = idx / (C * D_out * H_out * W_out);
    int rem = idx % (C * D_out * H_out * W_out);
    int c = rem / (D_out * H_out * W_out);
    rem = rem % (D_out * H_out * W_out);
    int d_out = rem / (H_out * W_out);
    rem = rem % (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;

    // Calculate input window for ConvTranspose
    int d_in_start = d_out * stride_d - padding_d;
    int h_in_start = h_out * stride_h - padding_h;
    int w_in_start = w_out * stride_w - padding_w;

    // Determine window bounds
    int d_in_end = d_in_start + kernel_d;
    int h_in_end = h_in_start + kernel_h;
    int w_in_end = w_in_start + kernel_w;

    // Clamp window to valid input range
    d_in_start = max(d_in_start, 0);
    h_in_start = max(h_in_start, 0);
    w_in_start = max(w_in_start, 0);
    d_in_end = min(d_in_end, D_in);
    h_in_end = min(h_in_end, H_in);
    w_in_end = min(w_in_end, W_in);

    // Compute maxpool window
    int maxpool_d_start = d_out * maxpool_stride_d - maxpool_padding_d;
    int maxpool_h_start = h_out * maxpool_stride_h - maxpool_padding_h;
    int maxpool_w_start = w_out * maxpool_stride_w - maxpool_padding_w;

    // Clamp maxpool window to valid input range
    maxpool_d_start = max(maxpool_d_start, 0);
    maxpool_h_start = max(maxpool_h_start, 0);
    maxpool_w_start = max(maxpool_w_start, 0);
    int maxpool_d_end = maxpool_d_start + maxpool_kernel_d;
    int maxpool_h_end = maxpool_h_start + maxpool_kernel_h;
    int maxpool_w_end = maxpool_w_start + maxpool_kernel_w;

    maxpool_d_end = min(maxpool_d_end, d_in_end);
    maxpool_h_end = min(maxpool_h_end, h_in_end);
    maxpool_w_end = min(maxpool_w_end, w_in_end);

    float max_val = -INFINITY;
    for (int d = maxpool_d_start; d < maxpool_d_end; ++d) {
        for (int h = maxpool_h_start; h < maxpool_h_end; ++h) {
            for (int w = maxpool_w_start; w < maxpool_w_end; ++w) {
                int input_idx = n * C * D_in * H_in * W_in +
                                c * D_in * H_in * W_in +
                                d * H_in * W_in +
                                h * W_in +
                                w;
                max_val = fmaxf(max_val, input[input_idx]);
            }
        }
    }

    // Apply scale, clamp, and write output
    float scaled_max = max_val * scale;
    scaled_max = fmaxf(scaled_max, 0.0f);
    scaled_max = fminf(scaled_max, 1.0f);
    output[idx] = scaled_max;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    float scale,
    int maxpool_kernel_d, int maxpool_kernel_h, int maxpool_kernel_w,
    int maxpool_stride_d, int maxpool_stride_h, int maxpool_stride_w,
    int maxpool_padding_d, int maxpool_padding_h, int maxpool_padding_w
) {
    // Get input dimensions
    int N = input.size(0);
    int C = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    // Calculate output dimensions
    int D_out = (D_in - 1) * stride_d + kernel_d - 2 * padding_d;
    int H_out = (H_in - 1) * stride_h + kernel_h - 2 * padding_h;
    int W_out = (W_in - 1) * stride_w + kernel_w - 2 * padding_w;

    // Create output tensor
    auto output = torch::empty({N, C, 1, 1, 1}, input.options());

    // Launch kernel
    int total_elements = N * C;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_transpose_maxpool_avgpool_clamp_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D_in, H_in, W_in,
        D_out, H_out, W_out,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        scale,
        maxpool_kernel_d, maxpool_kernel_h, maxpool_kernel_w,
        maxpool_stride_d, maxpool_stride_h, maxpool_stride_w,
        maxpool_padding_d, maxpool_padding_h, maxpool_padding_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    float scale,
    int maxpool_kernel_d, int maxpool_kernel_h, int maxpool_kernel_w,
    int maxpool_stride_d, int maxpool_stride_h, int maxpool_stride_w,
    int maxpool_padding_d, int maxpool_padding_h, int maxpool_padding_w
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scale, maxpool_kernel_size):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.scale = scale
        self.maxpool = nn.MaxPool3d(kernel_size=maxpool_kernel_size)
        self.global_avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.clamp_min = 0
        self.clamp_max = 1

    def forward(self, x):
        # Get parameters from submodules
        kernel_size = self.conv_transpose.kernel_size
        stride = self.conv_transpose.stride
        padding = self.conv_transpose.padding
        maxpool_kernel_size = self.maxpool.kernel_size

        # Get maxpool parameters
        maxpool_kernel_d, maxpool_kernel_h, maxpool_kernel_w = maxpool_kernel_size
        maxpool_stride = self.maxpool.stride
        maxpool_padding = self.maxpool.padding

        # Launch fused kernel
        return fused_ops.fused_ops_cuda(
            x,
            kernel_size[0], kernel_size[1], kernel_size[2],
            stride[0], stride[1], stride[2],
            padding[0], padding[1], padding[2],
            self.scale,
            maxpool_kernel_d, maxpool_kernel_h, maxpool_kernel_w,
            maxpool_stride[0], maxpool_stride[1], maxpool_stride[2],
            maxpool_padding[0], maxpool_padding[1], maxpool_padding[2]
        )