import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused conv transpose, add, clamp, scale, and divide
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_add_clamp_scale_divide_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N, int C_in, int H_in, W_in,
    int C_out, H_out, W_out,
    int kernel_h, kernel_w,
    int stride_h, stride_w,
    int padding_h, padding_w,
    int dilation_h, dilation_w,
    float scaling_factor
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    int n = idx / (C_out * H_out * W_out);
    int c_out = (idx / (H_out * W_out)) % C_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    float sum = 0.0f;
    int start_h = h_out * stride_h - padding_h;
    int start_w = w_out * stride_w - padding_w;

    for (int kh = 0; kh < kernel_h; ++kh) {
        int input_h = start_h + kh * dilation_h;
        if (input_h < 0 || input_h >= H_in) continue;
        for (int kw = 0; kw < kernel_w; ++kw) {
            int input_w = start_w + kw * dilation_w;
            if (input_w < 0 || input_w >= W_in) continue;
            int input_idx = n * C_in * H_in * W_in + c_out * H_in * W_in + input_h * W_in + input_w;
            sum += input[input_idx] * weight[kh * kernel_w + kw];
        }
    }

    float val = (sum + bias[c_out]) * scaling_factor;
    val = fminf(fmaxf(val, 0.0f), 1.0f) / scaling_factor;
    output[idx] = fminf(fmaxf(val, 0.0f), 1.0f);
}

torch::Tensor fused_ops(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float scaling_factor) {
    auto output = torch::empty_like(input);
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(0);
    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);
    int stride_h = input.stride(2);
    int stride_w = input.stride(3);
    int padding_h = input.padding(2);
    int padding_w = input.padding(3);
    int dilation_h = input.dilation(2);
    int dilation_w = input.dilation(3);

    int H_out = (H_in + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;

    int total = N * C_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total + block_size - 1) / block_size;

    fused_conv_transpose_add_clamp_scale_divide_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, H_out, W_out,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        dilation_h, dilation_w,
        scaling_factor
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float scaling_factor);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape, scaling_factor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_ops(x, self.conv_transpose.weight, self.bias, self.scaling_factor)