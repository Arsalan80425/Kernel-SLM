import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d + MaxPool3d + Sum
source = """
#include <torch/extension.h>

__global__ void conv_transpose_max_pool_sum_kernel(
    const float* input, float* output,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int pad_d, int pad_h, int pad_w,
    int pool_d, int pool_h, int pool_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    // Decompose index into N, C_out, H_out, W_out
    int n = idx / (C_out * H_out * W_out);
    int rem = idx % (C_out * H_out * W_out);
    int c_out = rem / (H_out * W_out);
    rem %= (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;

    // Calculate input window for ConvTranspose
    int d_start = h_out * stride_h - pad_h;
    int h_start = w_out * stride_w - pad_w;
    int w_start = h_out * stride_h - pad_h;
    int d_end = d_start + kernel_d;
    int h_end = h_start + kernel_h;
    int w_end = w_start + kernel_w;

    // Apply max pooling
    float max_val = -INFINITY;
    for (int d = d_start; d < d_end; ++d) {
        for (int h = h_start; h < h_end; ++h) {
            for (int w = w_start; w < w_end; ++w) {
                int c_in_idx = c_out * C_in / C_out;
                int input_idx = n * C_in * D_in * H_in * W_in +
                                c_in_idx * D_in * H_in * W_in +
                                d * H_in * W_in +
                                h * W_in +
                                w;
                max_val = fmaxf(max_val, input[input_idx]);
            }
        }
    }

    // Write output
    int output_idx = n * C_out * H_out * W_out + c_out * H_out * W_out + h_out * W_out + w_out;
    output[output_idx] = max_val;
}

torch::Tensor conv_transpose_max_pool_sum_cuda(
    torch::Tensor input,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int pad_d, int pad_h, int pad_w,
    int pool_d, int pool_h, int pool_w
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = C_in * kernel_d * kernel_h * kernel_w / (stride_d * stride_h * stride_w);
    int D_out = D_in * stride_d - 2 * pad_d;
    int H_out = H_in * stride_h - 2 * pad_h;
    int W_out = W_in * stride_w - 2 * pad_w;

    auto output = torch::empty({N, 1, D_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_max_pool_sum_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        pad_d, pad_h, pad_w,
        pool_d, pool_h, pool_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_max_pool_sum_cuda(torch::Tensor input, int kernel_d, int kernel_h, int kernel_w, int stride_d, int stride_h, int stride_w, int pad_d, int pad_h, int pad_w, int pool_d, int pool_h, int pool_w);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_max_pool_sum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.max_pool1 = nn.MaxPool3d(kernel_size=2)
        self.max_pool2 = nn.MaxPool3d(kernel_size=3)

    def forward(self, x):
        kernel_d, kernel_h, kernel_w = self.conv_transpose.kernel_size
        stride_d, stride_h, stride_w = self.conv_transpose.stride
        pad_d, pad_h, pad_w = self.conv_transpose.padding
        pool_d, pool_h, pool_w = self.max_pool1.kernel_size

        return conv_ext.conv_transpose_max_pool_sum_cuda(
            x,
            kernel_d, kernel_h, kernel_w,
            stride_d, stride_h, stride_w,
            pad_d, pad_h, pad_w,
            pool_d, pool_h, pool_w
        )