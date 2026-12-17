import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d + Add + HardSwish
source = """
#include <torch/extension.h>

__global__ void fused_conv_add_hardswish_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    int n = idx / (C_out * D_out * H_out * W_out);
    int remaining = idx % (C_out * D_out * H_out * W_out);
    int c_out = remaining / (D_out * H_out * W_out);
    remaining %= (D_out * H_out * W_out);
    int d_out = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        int d_in_start = d_out * stride_d - kd - padding_d;
        if (d_in_start < 0 || d_in_start >= D_in) continue;
        for (int kh = 0; kh < kernel_h; ++kh) {
            int h_in_start = h_out * stride_h - kh - padding_h;
            if (h_in_start < 0 || h_in_start >= H_in) continue;
            for (int kw = 0; kw < kernel_w; ++kw) {
                int w_in_start = w_out * stride_w - kw - padding_w;
                if (w_in_start < 0 || w_in_start >= W_in) continue;

                int d_in = d_in_start + output_padding_d;
                int h_in = h_in_start + output_padding_h;
                int w_in = w_in_start + output_padding_w;

                int input_idx = n * C_in * D_in * H_in * W_in +
                                c_out * D_in * H_in * W_in +
                                d_in * H_in * W_in +
                                h_in * W_in +
                                w_in;
                sum += input[input_idx];
            }
        }
    }

    float val = sum * weight[c_out] + bias[c_out];
    float hardswish = val * fminf(fmaxf(val / 6.0f + 0.5f, 0.0f), 1.0f);
    output[idx] = hardswish;
}

torch::Tensor fused_conv_add_hardswish_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int output_padding
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int kernel_d = kernel_size;
    int kernel_h = kernel_size;
    int kernel_w = kernel_size;

    int D_out = (D_in - 1) * stride + kernel_d - 2 * padding + output_padding;
    int H_out = (H_in - 1) * stride + kernel_h - 2 * padding + output_padding;
    int W_out = (W_in - 1) * stride + kernel_w - 2 * padding + output_padding;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_add_hardswish_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        kernel_d, kernel_h, kernel_w,
        stride, stride, stride,
        padding, padding, padding,
        output_padding, output_padding, output_padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_add_hardswish_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int output_padding
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_add_hardswish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        kernel_size = self.conv_transpose.kernel_size
        stride = self.conv_transpose.stride
        padding = self.conv_transpose.padding
        output_padding = self.conv_transpose.output_padding
        return fused_ops.fused_conv_add_hardswish_cuda(
            x, self.conv_transpose.weight, self.bias, 
            kernel_size, stride, padding, output_padding
        )