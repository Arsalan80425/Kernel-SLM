import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused conv transpose and operations
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_add_ops_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N,
    int C_in,
    int D_in,
    int H_in,
    int W_in,
    int C_out,
    int kernel_D,
    int kernel_H,
    int kernel_W,
    int stride_D,
    int stride_H,
    int stride_W,
    int padding_D,
    int padding_H,
    int padding_W,
    int output_padding_D,
    int output_padding_H,
    int output_padding_W,
    int D_out,
    int H_out,
    int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    int n = idx / (C_out * D_out * H_out * W_out);
    int remainder = idx % (C_out * D_out * H_out * W_out);
    int c_out = remainder / (D_out * H_out * W_out);
    remainder %= (D_out * H_out * W_out);
    int d_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    float sum = 0.0f;
    for (int kd = -padding_D; kd <= kernel_D - padding_D; ++kd) {
        int d_in = d_out * stride_D - kd + output_padding_D;
        if (d_in < padding_D || d_in >= D_in + padding_D) continue;
        for (int kh = -padding_H; kh <= kernel_H - padding_H; ++kh) {
            int h_in = h_out * stride_H - kh + output_padding_H;
            if (h_in < padding_H || h_in >= H_in + padding_H) continue;
            for (int kw = -padding_W; kw <= kernel_W - padding_W; ++kw) {
                int w_in = w_out * stride_W - kw + output_padding_W;
                if (w_in < padding_W || w_in >= W_in + padding_W) continue;

                int input_idx = n * C_in * D_in * H_in * W_in +
                               (c_out / kernel_D) * D_in * H_in * W_in +
                               (d_in - padding_D) * H_in * W_in +
                               (h_in - padding_H) * W_in +
                               (w_in - padding_W);
                sum += input[input_idx];
            }
        }
    }

    float weighted_sum = sum * weight[c_out % kernel_D];
    float val = weighted_sum + bias[c_out];
    val = val + weighted_sum + weighted_sum;
    output[idx] = val;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int kernel_D = weight.size(2);
    int kernel_H = weight.size(3);
    int kernel_W = weight.size(4);

    int stride_D = input.stride(2);
    int stride_H = input.stride(3);
    int stride_W = input.stride(4);

    int padding_D = (input.size(2) - kernel_D) / 2;
    int padding_H = (input.size(3) - kernel_H) / 2;
    int padding_W = (input.size(4) - kernel_W) / 2;

    int output_padding_D = kernel_D % 2;
    int output_padding_H = kernel_H % 2;
    int output_padding_W = kernel_W % 2;

    int D_out = (input.size(2) - kernel_D) / stride_D + output_padding_D + 1;
    int H_out = (input.size(3) - kernel_H) / stride_H + output_padding_H + 1;
    int W_out = (input.size(4) - kernel_W) / stride_W + output_padding_W + 1;

    auto output = torch::empty({N, weight.size(0), D_out, H_out, W_out}, input.options());

    int num_elements = N * weight.size(0) * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_conv_transpose_add_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N,
        C_in,
        D_in,
        H_in,
        W_in,
        weight.size(0),
        kernel_D,
        kernel_H,
        kernel_W,
        stride_D,
        stride_H,
        stride_W,
        padding_D,
        padding_H,
        padding_W,
        output_padding_D,
        output_padding_H,
        output_padding_W,
        D_out,
        H_out,
        W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return fused_ops.fused_ops_cuda(x, self.conv_transpose.weight, self.bias)