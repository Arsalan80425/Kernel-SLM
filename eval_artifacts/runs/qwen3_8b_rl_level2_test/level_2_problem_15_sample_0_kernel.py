import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d + BatchNorm + Mean Subtract
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_batch_norm_mean_subtract_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    const float* running_mean,
    const float* running_var,
    const float* saved_inv_std,
    float* output,
    int N,
    int C_in,
    int D_in,
    int H_in,
    int W_in,
    int Kd,
    int Kh,
    int Kw,
    int Sd,
    int Sh,
    int Sw,
    float eps,
    int C_out,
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

    int c_in = c_out / weight_dim[0];
    int k_d = c_out % weight_dim[0] / weight_dim[1];
    int k_h = (c_out % weight_dim[0] % weight_dim[1]) / weight_dim[2];
    int k_w = c_out % weight_dim[0] % weight_dim[1] % weight_dim[2];

    int d_in_start = d_out * Sd - k_d + padding_d;
    int h_in_start = h_out * Sh - k_h + padding_h;
    int w_in_start = w_out * Sw - k_w + padding_w;

    float sum = 0.0f;
    for (int kd = 0; kd < Kd; ++kd) {
        int d_in = d_in_start + kd;
        if (d_in < 0 || d_in >= D_in) continue;
        for (int kh = 0; kh < Kh; ++kh) {
            int h_in = h_in_start + kh;
            if (h_in < 0 || h_in >= H_in) continue;
            for (int kw = 0; kw < Kw; ++kw) {
                int w_in = w_in_start + kw;
                if (w_in < 0 || w_in >= W_in) continue;
                int input_idx = n * C_in * D_in * H_in * W_in + c_in * D_in * H_in * W_in + d_in * H_in * W_in + h_in * W_in + w_in;
                sum += input[input_idx] * weight[kd * Kh * Kw + kh * Kw + kw];
            }
        }
    }

    float val = sum;
    if (bias) val += bias[c_out];
    val = (val - running_mean[c_out]) * saved_inv_std[c_out] + running_mean[c_out];
    val -= running_mean[c_out];
    output[idx] = val;
}

torch::Tensor fused_conv_transpose_batch_norm_mean_subtract_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor saved_inv_std,
    int kernel_size,
    int stride,
    int padding
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int Kd = kernel_size;
    int Kh = kernel_size;
    int Kw = kernel_size;
    int Sd = stride;
    int Sh = stride;
    int Sw = stride;

    int C_out = weight.size(0);
    int weight_dim = weight.size(1);
    int D_out = (D_in - Kd + 2 * padding) / Sd + 1;
    int H_out = (H_in - Kh + 2 * padding) / Sh + 1;
    int W_out = (W_in - Kw + 2 * padding) / Sw + 1;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_transpose_batch_norm_mean_subtract_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        running_mean.const_data_ptr<float>(),
        running_var.const_data_ptr<float>(),
        saved_inv_std.const_data_ptr<float>(),
        output.data_ptr<float>(),
        N,
        C_in,
        D_in,
        H_in,
        W_in,
        Kd,
        Kh,
        Kw,
        Sd,
        Sh,
        Sw,
        1e-5,
        C_out,
        D_out,
        H_out,
        W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_batch_norm_mean_subtract_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor saved_inv_std,
    int kernel_size,
    int stride,
    int padding
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_batch_norm_mean_subtract_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias=True):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        self.batch_norm = nn.BatchNorm3d(out_channels)

    def forward(self, x):
        return fused_ops.fused_conv_transpose_batch_norm_mean_subtract_cuda(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias if self.conv_transpose.bias is not None else torch.empty(0),
            self.batch_norm.running_mean,
            self.batch_norm.running_var,
            self.batch_norm.weight.reciprocal() * self.batch_norm.eps,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0]
        )