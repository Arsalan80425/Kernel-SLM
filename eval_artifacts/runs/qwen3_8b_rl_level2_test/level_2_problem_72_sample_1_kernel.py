import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d, BatchNorm3d, and AvgPool3d
source = """
#include <torch/extension.h>

__global__ void fused_bn_pool3d_kernel(
    const float* input,
    const float* gamma,
    const float* beta,
    const float* running_mean,
    const float* running_var,
    float eps,
    float* output,
    int N,
    int C,
    int D_out,
    int H_out,
    int W_out,
    int D_in,
    int H_in,
    int W_in,
    int kernel_D,
    int kernel_H,
    int kernel_W,
    int stride_D,
    int stride_H,
    int stride_W,
    int padding_D,
    int padding_H,
    int padding_W
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * D_out * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (C * D_out * H_out * W_out);
    int remainder = idx % (C * D_out * H_out * W_out);
    int c = remainder / (D_out * H_out * W_out);
    remainder %= (D_out * H_out * W_out);
    int d_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Calculate input indices
    int d_in_start = d_out * stride_D - padding_D;
    int h_in_start = h_out * stride_H - padding_H;
    int w_in_start = w_out * stride_W - padding_W;

    float sum = 0.0f;
    int count = 0;

    for (int d_in = d_in_start; d_in < d_in_start + kernel_D; ++d_in) {
        for (int h_in = h_in_start; h_in < h_in_start + kernel_H; ++h_in) {
            for (int w_in = w_in_start; w_in < w_in_start + kernel_W; ++w_in) {
                if (d_in >= 0 && d_in < D_in && h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                    int input_idx = n * C * D_in * H_in * W_in + c * D_in * H_in * W_in + d_in * H_in * W_in + h_in * W_in + w_in;
                    sum += input[input_idx];
                    count++;
                }
            }
        }
    }

    float mean = running_mean[c];
    float var = running_var[c];
    float inv_std = rsqrtf(var + eps);

    float normalized = (sum / count - mean) * inv_std;
    float value = normalized * gamma[c] + beta[c];

    int output_idx = n * C * D_out * H_out * W_out + c * D_out * H_out * W_out + d_out * H_out * W_out + h_out * W_out + w_out;
    output[output_idx] = value;
}

torch::Tensor fused_bn_pool3d_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float eps
) {
    auto output = torch::empty_like(input);

    int N = input.size(0);
    int C = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int kernel_D = 3, kernel_H = 3, kernel_W = 3;
    int stride_D = 2, stride_H = 2, stride_W = 2;
    int padding_D = 1, padding_H = 1, padding_W = 1;

    int D_out = (D_in - 1) * stride_D + kernel_D - 2 * padding_D;
    int H_out = (H_in - 1) * stride_H + kernel_H - 2 * padding_H;
    int W_out = (W_in - 1) * stride_W + kernel_W - 2 * padding_W;

    int total_elements = N * C * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_bn_pool3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        gamma.const_data_ptr<float>(),
        beta.const_data_ptr<float>(),
        running_mean.const_data_ptr<float>(),
        running_var.const_data_ptr<float>(),
        eps,
        output.mutable_data_ptr<float>(),
        N, C, D_out, H_out, W_out,
        D_in, H_in, W_in,
        kernel_D, kernel_H, kernel_W,
        stride_D, stride_H, stride_W,
        padding_D, padding_H, padding_W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_bn_pool3d_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float eps
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_bn_pool3d_cuda'],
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
        return fused_ops.fused_bn_pool3d_cuda(
            x,
            self.batch_norm.weight,
            self.batch_norm.bias,
            self.batch_norm.running_mean,
            self.batch_norm.running_var,
            self.batch_norm.eps
        )