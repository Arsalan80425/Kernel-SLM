import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused conv transpose, add bias, clamp, scale, clamp, divide
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_add_clamp_scale_div_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int N, int C_in, int H_in, W_in,
    int C_out, int H_out, W_out,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int output_padding_h, int output_padding_w,
    float scaling_factor
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    int n = idx / (C_out * H_out * W_out);
    int remaining = idx % (C_out * H_out * W_out);
    int c_out = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    int start_h = h_out * stride_h - padding_h;
    int start_w = w_out * stride_w - padding_w;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_in = start_h + kh;
        if (h_in < 0 || h_in >= H_in) continue;
        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_in = start_w + kw;
            if (w_in < 0 || w_in >= W_in) continue;
            int input_idx = n * C_in * H_in * W_in + c_in * H_in * W_in + h_in * W_in + w_in;
            sum += input[input_idx] * weight[c_out * C_in * kernel_h * kernel_w + kh * kernel_w + kw];
        }
    }

    sum += bias[c_out];
    sum = fmaxf(0.0f, fminf(sum, 1.0f));
    sum *= scaling_factor;
    sum = fmaxf(0.0f, fminf(sum, 1.0f));
    sum /= scaling_factor;

    int output_idx = n * C_out * H_out * W_out + c_out * H_out * W_out + h_out * W_out + w_out;
    output[output_idx] = sum;
}

torch::Tensor fused_conv_transpose_add_clamp_scale_div_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_h, int kernel_w, int stride_h, int stride_w,
    int padding_h, int padding_w, int output_padding_h, int output_padding_w,
    float scaling_factor
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = weight.size(0);
    int H_out = (H_in + 2 * padding_h - output_padding_h) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - output_padding_w) / stride_w + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_transpose_add_clamp_scale_div_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, H_out, W_out,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        output_padding_h, output_padding_w,
        scaling_factor
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_add_clamp_scale_div_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_h, int kernel_w, int stride_h, int stride_w,
    int padding_h, int padding_w, int output_padding_h, int output_padding_w,
    float scaling_factor
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_add_clamp_scale_div_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape, scaling_factor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        kernel_h = self.conv_transpose.kernel_size[0]
        kernel_w = self.conv_transpose.kernel_size[1]
        stride_h = self.conv_transpose.stride[0]
        stride_w = self.conv_transpose.stride[1]
        padding_h = self.conv_transpose.padding[0]
        padding_w = self.conv_transpose.padding[1]
        output_padding_h = self.conv_transpose.output_padding[0]
        output_padding_w = self.conv_transpose.output_padding[1]

        return fused_ops.fused_conv_transpose_add_clamp_scale_div_cuda(
            x, self.conv_transpose.weight, self.bias,
            kernel_h, kernel_w, stride_h, stride_w,
            padding_h, padding_w, output_padding_h, output_padding_w,
            self.scaling_factor
        )