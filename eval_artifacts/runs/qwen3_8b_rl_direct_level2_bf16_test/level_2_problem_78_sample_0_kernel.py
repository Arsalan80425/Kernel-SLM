import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused CUDA kernel for ConvTranspose3d + MaxPool3d + Sum
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_maxpool_sum_kernel(
    const float* input, float* output,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int pool_d, int pool_h, int pool_w,
    int pool_stride_d, int pool_stride_h, int pool_stride_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    // Decompose index into N, C_out, D_out, H_out, W_out
    int n = idx / (C_out * D_out * H_out * W_out);
    int rem = idx % (C_out * D_out * H_out * W_out);
    int c_out = rem / (D_out * H_out * W_out);
    rem %= (D_out * H_out * W_out);
    int d_out = rem / (H_out * W_out);
    rem %= (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;

    // Calculate input spatial dimensions
    int d_in = d_out * stride_d - padding_d;
    int h_in = h_out * stride_h - padding_h;
    int w_in = w_out * stride_w - padding_w;

    // Calculate output spatial dimensions
    int d_out_total = d_out * stride_d + padding_d;
    int h_out_total = h_out * stride_h + padding_h;
    int w_out_total = w_out * stride_w + padding_w;

    // Apply max pooling
    float max_val = -INFINITY;
    for (int d = 0; d < pool_d; ++d) {
        int d_in_start = d_out_total * stride_d + padding_d + d;
        if (d_in_start < 0 || d_in_start >= D_in) continue;

        for (int h = 0; h < pool_h; ++h) {
            int h_in_start = h_out_total * stride_h + padding_h + h;
            if (h_in_start < 0 || h_in_start >= H_in) continue;

            for (int w = 0; w < pool_w; ++w) {
                int w_in_start = w_out_total * stride_w + padding_w + w;
                if (w_in_start < 0 || w_in_start >= W_in) continue;

                int input_idx = n * C_in * D_in * H_in * W_in +
                                c_out * D_in * H_in * W_in +
                                d_in_start * H_in * W_in +
                                h_in_start * W_in +
                                w_in_start;
                max_val = fmaxf(max_val, input[input_idx]);
            }
        }
    }

    // Write output
    int output_idx = n * C_out * D_out * H_out * W_out +
                     c_out * D_out * H_out * W_out +
                     d_out * H_out * W_out +
                     h_out * W_out +
                     w_out;
    output[output_idx] = max_val;
}

torch::Tensor fused_conv_transpose_maxpool_sum_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int pool_d,
    int pool_h,
    int pool_w,
    int pool_stride_d,
    int pool_stride_h,
    int pool_stride_w
) {
    // Get input dimensions
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    // Calculate output dimensions
    int kernel_d = kernel_size;
    int kernel_h = kernel_size;
    int kernel_w = kernel_size;
    int stride_d = stride;
    int stride_h = stride;
    int stride_w = stride;
    int padding_d = padding;
    int padding_h = padding;
    int padding_w = padding;

    int D_out = (D_in - kernel_d + 2 * padding_d) / stride_d + 1;
    int H_out = (H_in - kernel_h + 2 * padding_h) / stride_h + 1;
    int W_out = (W_in - kernel_w + 2 * padding_w) / stride_w + 1;

    // Create output tensor
    auto output = torch::empty({N, 1, D_out, H_out, W_out}, input.options());

    // Launch kernel
    int num_elements = N * 1 * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_conv_transpose_maxpool_sum_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        1, D_out, H_out, W_out,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        pool_d, pool_h, pool_w,
        pool_stride_d, pool_stride_h, pool_stride_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_maxpool_sum_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int pool_d, int pool_h, int pool_w, int pool_stride_d, int pool_stride_h, int pool_stride_w);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_maxpool_sum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.max_pool1 = nn.MaxPool3d(kernel_size=2)
        self.max_pool2 = nn.MaxPool3d(kernel_size=3)

    def forward(self, x):
        return fused_ops.fused_conv_transpose_maxpool_sum_cuda(
            x,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0],
            self.max_pool1.kernel_size[0],
            self.max_pool1.kernel_size[1],
            self.max_pool1.kernel_size[2],
            self.max_pool1.stride[0],
            self.max_pool1.stride[1],
            self.max_pool1.stride[2]
        )