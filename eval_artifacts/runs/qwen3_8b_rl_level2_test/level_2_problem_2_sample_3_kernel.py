import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused ConvTranspose + bias + clamp + scale + clamp + divide
source = """
#include <torch/extension.h>

__global__ void conv_transpose_bias_clamp_scale_kernel(
    const float* input, const float* bias, float scaling_factor,
    float* output, int N, int C_in, int H_in, W_in,
    int C_out, H_out, W_out,
    int kernel_h, kernel_w,
    int stride_h, stride_w,
    int padding_h, padding_w,
    int output_padding_h, output_padding_w
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= N * C_out * H_out * W_out) return;

    // Calculate output indices
    int n = index / (C_out * H_out * W_out);
    int remaining = index % (C_out * H_out * W_out);
    int c_out = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    // Calculate input indices (k_out, k_in)
    int k_out = (h_out - kernel_h + 2 * padding_h + output_padding_h) / stride_h;
    int k_in = (w_out - kernel_w + 2 * padding_w + output_padding_w) / stride_w;

    // Compute sum of input * weight + bias
    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_in = k_out * stride_h - padding_h + kh;
        if (h_in < 0 || h_in >= H_in) continue;
        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_in = k_in * stride_w - padding_w + kw;
            if (w_in < 0 || w_in >= W_in) continue;
            sum += input[n * C_in * H_in * W_in + k_in * C_in * H_in * W_in + 
                        h_in * C_in * W_in + w_in];
        }
    }

    // Apply operations
    float val = sum + bias[c_out];
    val = fmaxf(0.0f, fminf(1.0f, val));
    val = val * scaling_factor;
    val = fmaxf(0.0f, fminf(1.0f, val));
    val = val / scaling_factor;

    output[index] = val;
}

torch::Tensor fused_op_cuda(
    torch::Tensor input, torch::Tensor bias, float scaling_factor,
    int kernel_h, int kernel_w, int stride_h, int stride_w,
    int padding_h, int padding_w, int output_padding_h, int output_padding_w
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = bias.size(0);
    int H_out = input.size(2) * stride_h - 2 * padding_h - output_padding_h;
    int W_out = input.size(3) * stride_w - 2 * padding_w - output_padding_w;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());
    
    int num_elements = N * C_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    conv_transpose_bias_clamp_scale_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        scaling_factor,
        output.mutable_data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, H_out, W_out,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        output_padding_h, output_padding_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_op_cuda(torch::Tensor input, torch::Tensor bias, float scaling_factor,
                           int kernel_h, int kernel_w, int stride_h, int stride_w,
                           int padding_h, int padding_w, int output_padding_h, int output_padding_w);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_op_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape, scaling_factor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_op_cuda(
            x,
            self.bias,
            self.scaling_factor,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.kernel_size[1],
            self.conv_transpose.stride[0],
            self.conv_transpose.stride[1],
            self.conv_transpose.padding[0],
            self.conv_transpose.padding[1],
            self.conv_transpose.output_padding[0],
            self.conv_transpose.output_padding[1]
        )