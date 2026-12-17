import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for ConvTranspose3d, BatchNorm3d, and AvgPool3d
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_batchnorm_avgpool3d_kernel(
    const float* input, const float* weight, const float* bias, const float* running_mean, const float* running_var,
    float* output, int N, int C, int D_in, int H_in, int W_in, int D_out, int H_out, int W_out,
    int kernel_D, int kernel_H, int kernel_W, int stride_D, int stride_H, int stride_W,
    int padding_D, int padding_H, int padding_W, float eps, float momentum
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * D_out * H_out * W_out) return;

    int n = idx / (C * D_out * H_out * W_out);
    int remainder = idx % (C * D_out * H_out * W_out);
    int c = remainder / (D_out * H_out * W_out);
    remainder %= (D_out * H_out * W_out);
    int d_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    int d_in_start = d_out * stride_D - padding_D;
    int h_in_start = h_out * stride_H - padding_H;
    int w_in_start = w_out * stride_W - padding_W;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_D; ++kd) {
        for (int kh = 0; kh < kernel_H; ++kh) {
            for (int kw = 0; kw < kernel_W; ++kw) {
                int d_in = d_in_start + kd;
                int h_in = h_in_start + kh;
                int w_in = w_in_start + kw;

                if (d_in >= 0 && d_in < D_in && h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                    int input_idx = n * C * D_in * H_in * W_in + c * D_in * H_in * W_in + d_in * H_in * W_in + h_in * W_in + w_in;
                    float val = input[input_idx] * weight[kd * kernel_H * kernel_W + kh * kernel_W + kw];
                    sum += val;
                }
            }
        }
    }

    float inv_std = rsqrtf(running_var[c] + eps);
    sum = (sum - running_mean[c]) * inv_std;
    sum = sum * bias[c] + weight[kernel_D * kernel_H * kernel_W + c * kernel_H * kernel_W * C + c * kernel_H * kernel_W * C];

    int output_idx = n * C * D_out * H_out * W_out + c * D_out * H_out * W_out + d_out * H_out * W_out + h_out * W_out + w_out;
    output[output_idx] = sum;
}

torch::Tensor fused_conv_transpose_batchnorm_avgpool3d_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor running_mean, torch::Tensor running_var,
    float eps, float momentum
) {
    int N = input.size(0);
    int C = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int kernel_D = weight.size(2);
    int kernel_H = weight.size(3);
    int kernel_W = weight.size(4);
    int D_out = (D_in - 1) * stride_D + kernel_D - 2 * padding_D;
    int H_out = (H_in - 1) * stride_H + kernel_H - 2 * padding_H;
    int W_out = (W_in - 1) * stride_W + kernel_W - 2 * padding_W;

    auto output = torch::empty({N, C, D_out, H_out, W_out}, input.options());

    int total_elements = N * C * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_transpose_batchnorm_avgpool3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        running_mean.const_data_ptr<float>(),
        running_var.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, D_in, H_in, W_in, D_out, H_out, W_out,
        kernel_D, kernel_H, kernel_W, stride_D, stride_H, stride_W,
        padding_D, padding_H, padding_W,
        eps, momentum
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_batchnorm_avgpool3d_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor running_mean, torch::Tensor running_var,
    float eps, float momentum
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_batchnorm_avgpool3d_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.batch_norm = nn.BatchNorm3d(out_channels)
        self.avg_pool1 = nn.AvgPool3d(kernel_size=2)
        self.avg_pool2 = nn.AvgPool3d(kernel_size=2)

    def forward(self, x):
        return fused_ops.fused_conv_transpose_batchnorm_avgpool3d_cuda(
            x, self.conv_transpose.weight, self.conv_transpose.bias,
            self.batch_norm.running_mean, self.batch_norm.running_var,
            self.batch_norm.eps, self.batch_norm.momentum
        )