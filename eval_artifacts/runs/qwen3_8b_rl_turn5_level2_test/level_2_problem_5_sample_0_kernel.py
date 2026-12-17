import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Corrected CUDA kernel for fused ConvTranspose + add + tanh
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_add_tanh_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N,
    int C_in,
    int H_in,
    int W_in,
    int C_out,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    int n = idx / (C_out * H_out * W_out);
    int remaining = idx % (C_out * H_out * W_out);
    int c_out = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    int h_in_start = h_out * stride_h - padding_h;
    int w_in_start = w_out * stride_w - padding_w;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_in = h_in_start + kh;
        if (h_in < 0 || h_in >= H_in) continue;
        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_in = w_in_start + kw;
            if (w_in < 0 || w_in >= W_in) continue;
            int input_idx = n * C_in * H_in * W_in + c_out * H_in * W_in + h_in * W_in + w_in;
            sum += input[input_idx] * weight[kh * kernel_w + kw];
        }
    }

    sum -= bias[c_out];
    output[idx] = tanhf(sum);
}

torch::Tensor fused_conv_transpose_add_tanh_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w
) {
    auto output = torch::empty_like(input);
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(0);

    int H_out = (H_in - 1) * stride_h + kernel_h - 2 * padding_h + output_padding_h;
    int W_out = (W_in - 1) * stride_w + kernel_w - 2 * padding_w + output_padding_w;

    int total_elements = N * C_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_transpose_add_tanh_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, H_in, W_in, C_out, kernel_h, kernel_w,
        stride_h, stride_w, padding_h, padding_w,
        output_padding_h, output_padding_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_add_tanh_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w
);
"""

# Load the corrected CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_add_tanh_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape, stride=2, padding=1, output_padding=1):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        kernel_h = self.conv_transpose.kernel_size[0]
        kernel_w = self.conv_transpose.kernel_size[1]
        stride_h = self.conv_transpose.stride[0]
        stride_w = self.conv_transpose.stride[1]
        padding_h = self.conv_transpose.padding[0]
        padding_w = self.conv_transpose.padding[1]
        output_padding_h = self.conv_transpose.output_padding[0]
        output_padding_w = self.conv_transpose.output_padding[1]
        return fused_ops.fused_conv_transpose_add_tanh_cuda(
            x,
            self.conv_transpose.weight,
            self.bias,
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            padding_h,
            padding_w,
            output_padding_h,
            output_padding_w
        )