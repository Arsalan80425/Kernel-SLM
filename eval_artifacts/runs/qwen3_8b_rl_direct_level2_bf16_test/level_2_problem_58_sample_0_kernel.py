import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d, LogSumExp, HardSwish, and clamp operations
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(
    const float* input,
    float* output,
    int N,
    int C_in,
    int D_in,
    int H_in,
    int W_in,
    int C_out,
    int D_out,
    int H_out,
    int W_out,
    int kernel_d,
    int kernel_h,
    int kernel_w,
    int stride_d,
    int stride_h,
    int stride_w,
    const float* bias,
    int total_elements
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    // Calculate output indices
    int n = idx / (C_out * D_out * H_out * W_out);
    int c_out = (idx / (D_out * H_out * W_out)) % C_out;
    int d_out = (idx / (H_out * W_out)) % D_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    // Calculate input indices for each channel
    float max_val = -INFINITY;
    for (int c_in = 0; c_in < C_in; ++c_in) {
        int d_in_start = d_out * stride_d - padding;
        int h_in_start = h_out * stride_h - padding;
        int w_in_start = w_out * stride_w - padding;

        for (int kd = 0; kd < kernel_d; ++kd) {
            int d_in = d_in_start + kd;
            if (d_in < 0 || d_in >= D_in) continue;

            for (int kh = 0; kh < kernel_h; ++kh) {
                int h_in = h_in_start + kh;
                if (h_in < 0 || h_in >= H_in) continue;

                for (int kw = 0; kw < kernel_w; ++kw) {
                    int w_in = w_in_start + kw;
                    if (w_in < 0 || w_in >= W_in) continue;

                    int input_idx = n * C_in * D_in * H_in * W_in +
                                    c_in * D_in * H_in * W_in +
                                    d_in * H_in * W_in +
                                    h_in * W_in +
                                    w_in;
                    max_val = fmaxf(max_val, input[input_idx]);
                }
            }
        }
    }

    // LogSumExp
    float sum = 0.0f;
    for (int c_in = 0; c_in < C_in; ++c_in) {
        int d_in_start = d_out * stride_d - padding;
        int h_in_start = h_out * stride_h - padding;
        int w_in_start = w_out * stride_w - padding;

        for (int kd = 0; kd < kernel_d; ++kd) {
            int d_in = d_in_start + kd;
            if (d_in < 0 || d_in >= D_in) continue;

            for (int kh = 0; kh < kernel_h; ++kh) {
                int h_in = h_in_start + kh;
                if (h_in < 0 || h_in >= H_in) continue;

                for (int kw = 0; kw < kernel_w; ++kw) {
                    int w_in = w_in_start + kw;
                    if (w_in < 0 || w_in >= W_in) continue;

                    int input_idx = n * C_in * D_in * H_in * W_in +
                                    c_in * D_in * H_in * W_in +
                                    d_in * H_in * W_in +
                                    h_in * W_in +
                                    w_in;
                    sum += expf(input[input_idx] - max_val);
                }
            }
        }
    }
    float log_sum = logf(sum) + max_val;

    // HardSwish and clamp
    float x = log_sum;
    float shifted = x + 3.0f;
    float sigmoid = 1.0f / (1.0f + expf(-shifted));
    x = x * sigmoid / 6.0f;

    // Subtract bias and clamp
    x -= bias[0];
    x = fmaxf(-1.0f, fminf(x, 1.0f));

    // Write output
    int output_idx = n * C_out * D_out * H_out * W_out +
                     c_out * D_out * H_out * W_out +
                     d_out * H_out * W_out +
                     h_out * W_out +
                     w_out;
    output[output_idx] = x;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    int kernel_d,
    int kernel_h,
    int kernel_w,
    int stride_d,
    int stride_h,
    int stride_w,
    torch::Tensor bias
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);
    int C_out = input.size(1);
    int D_out = input.size(2) * stride_d - 2 * padding;
    int H_out = input.size(3) * stride_h - 2 * padding;
    int W_out = input.size(4) * stride_w - 2 * padding;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N,
        C_in,
        D_in,
        H_in,
        W_in,
        C_out,
        D_out,
        H_out,
        W_out,
        kernel_d,
        kernel_h,
        kernel_w,
        stride_d,
        stride_h,
        stride_w,
        bias.const_data_ptr<float>(),
        total_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, int kernel_d, int kernel_h, int kernel_w, int stride_d, int stride_h, int stride_w, torch::Tensor bias);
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(1, 1, 1, 1))

    def forward(self, x):
        kernel_d = self.conv_transpose.kernel_size[0]
        kernel_h = self.conv_transpose.kernel_size[1]
        kernel_w = self.conv_transpose.kernel_size[2]
        stride_d = self.conv_transpose.stride[0]
        stride_h = self.conv_transpose.stride[1]
        stride_w = self.conv_transpose.stride[2]
        return fused_ops.fused_ops_cuda(x, kernel_d, kernel_h, kernel_w, stride_d, stride_h, stride_w, self.bias)