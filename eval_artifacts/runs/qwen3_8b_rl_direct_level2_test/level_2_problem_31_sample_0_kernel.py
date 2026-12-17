import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused conv + min + add + mul
source = """
#include <torch/extension.h>

__global__ void fused_conv_min_add_mul_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int N, int C_in, int H_in, int W_in,
    int C_out, int H_out, int W_out, int kernel_size,
    float constant_value, float scaling_factor,
    int stride_h, int stride_w, int padding_h, int padding_w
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
    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int h_in = h_in_start + kh;
            int w_in = w_in_start + kw;
            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                int input_idx = n * C_in * H_in * W_in +
                                c_out * H_in * W_in +
                                h_in * W_in +
                                w_in;
                sum += input[input_idx];
            }
        }
    }

    float avg = sum / (kernel_size * kernel_size);
    float min_val = fminf(avg, constant_value);
    float val = (min_val + bias[c_out]) * scaling_factor;
    output[idx] = val;
}

torch::Tensor fused_conv_min_add_mul_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, float constant_value, float scaling_factor,
    int stride_h, int stride_w, int padding_h, int padding_w
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(0);
    int H_out = (H_in + 2 * padding_h - kernel_size) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - kernel_size) / stride_w + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_min_add_mul_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, H_out, W_out, kernel_size,
        constant_value, scaling_factor,
        stride_h, stride_w, padding_h, padding_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_min_add_mul_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, float constant_value, float scaling_factor,
    int stride_h, int stride_w, int padding_h, int padding_w
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_min_add_mul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, constant_value, bias_shape, scaling_factor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.constant_value = constant_value
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_conv_min_add_mul_cuda(
            x, self.conv.weight, self.bias,
            self.conv.kernel_size[0], self.constant_value, self.scaling_factor,
            self.conv.stride[0], self.conv.stride[1],
            self.conv.padding[0], self.conv.padding[1]
        )