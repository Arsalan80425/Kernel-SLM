import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused conv transpose, add, and HardSwish
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_add_hardswish_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    const float* add_input,
    float* output,
    int N,
    int C_in,
    int C_out,
    int D_in,
    int H_in,
    int W_in,
    int kernel_size_d,
    int kernel_size_h,
    int kernel_size_w,
    int stride_d,
    int stride_h,
    int stride_w,
    int padding_d,
    int padding_h,
    int padding_w,
    int output_padding_d,
    int output_padding_h,
    int output_padding_w,
    int D_out,
    int H_out,
    int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    int n = idx / (C_out * D_out * H_out * W_out);
    int rem = idx % (C_out * D_out * H_out * W_out);
    int c_out = rem / (D_out * H_out * W_out);
    rem %= (D_out * H_out * W_out);
    int d_out = rem / (H_out * W_out);
    rem %= (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;

    float sum = 0.0f;
    for (int kd = -padding_d; kd <= kernel_size_d - padding_d; ++kd) {
        int d_in_start = d_out * stride_d - kd - padding_d;
        if (d_in_start < 0 || d_in_start >= D_in) continue;
        for (int kh = -padding_h; kh <= kernel_size_h - padding_h; ++kh) {
            int h_in_start = h_out * stride_h - kh - padding_h;
            if (h_in_start < 0 || h_in_start >= H_in) continue;
            for (int kw = -padding_w; kw <= kernel_size_w - padding_w; ++kw) {
                int w_in_start = w_out * stride_w - kw - padding_w;
                if (w_in_start < 0 || w_in_start >= W_in) continue;

                int c_in = c_out;
                int d_in = d_in_start;
                int h_in = h_in_start;
                int w_in = w_in_start;

                int input_idx = n * C_in * D_in * H_in * W_in +
                                c_in * D_in * H_in * W_in +
                                d_in * H_in * W_in +
                                h_in * W_in +
                                w_in;
                sum += input[input_idx] * weight[c_out * C_in * kernel_size_d * kernel_size_h * kernel_size_w +
                                               kd * kernel_size_h * kernel_size_w +
                                               kh * kernel_size_w +
                                               kw];
            }
        }
    }

    sum += bias[c_out];
    float hardswish = sum * fminf(fmaxf(sum / 6.0f + 0.5f, 0.0f), 1.0f);
    output[idx] = hardswish + add_input[n * C_out * D_out * H_out * W_out + c_out * D_out * H_out * W_out + d_out * H_out * W_out + h_out * W_out + w_out];
}

torch::Tensor fused_conv_transpose_add_hardswish_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor add_input
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int kernel_size_d = weight.size(2);
    int kernel_size_h = weight.size(3);
    int kernel_size_w = weight.size(4);

    int stride_d = 2;
    int stride_h = 2;
    int stride_w = 2;

    int padding_d = 1;
    int padding_h = 1;
    int padding_w = 1;

    int output_padding_d = 1;
    int output_padding_h = 1;
    int output_padding_w = 1;

    int D_out = (D_in - 1) * stride_d + kernel_size_d - 2 * padding_d + output_padding_d;
    int H_out = (H_in - 1) * stride_h + kernel_size_h - 2 * padding_h + output_padding_h;
    int W_out = (W_in - 1) * stride_w + kernel_size_w - 2 * padding_w + output_padding_w;

    auto output = torch::empty({N, C_in, D_out, H_out, W_out}, input.options());

    int total_elements = N * C_in * D_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_transpose_add_hardswish_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        add_input.data_ptr<float>(),
        output.data_ptr<float>(),
        N,
        C_in,
        C_in,
        D_in,
        H_in,
        W_in,
        kernel_size_d,
        kernel_size_h,
        kernel_size_w,
        stride_d,
        stride_h,
        stride_w,
        padding_d,
        padding_h,
        padding_w,
        output_padding_d,
        output_padding_h,
        output_padding_w,
        D_out,
        H_out,
        W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_add_hardswish_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor add_input
);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_add_hardswish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        return fused_ops.fused_conv_transpose_add_hardswish_cuda(
            x,
            self.conv_transpose.weight,
            self.bias,
            add_input
        )