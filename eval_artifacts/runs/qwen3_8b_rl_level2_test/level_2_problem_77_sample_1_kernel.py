import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + BatchNorm + GlobalAvgPool
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_batchnorm_avgpool_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    const float* running_mean,
    const float* running_var,
    float* output,
    int N,
    int C_in,
    int C_out,
    int D_in,
    int H_in,
    int W_in,
    int D_out,
    int H_out,
    int W_out,
    int kernel_D,
    int kernel_H,
    int kernel_W,
    float scale_factor,
    float eps,
    float momentum,
    bool training
) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= N) return;

    int C_out_total = C_out * D_out * H_out * W_out;
    int c_out_idx = threadIdx.x;
    if (c_out_idx >= C_out_total) return;

    int c_out = c_out_idx / (D_out * H_out * W_out);
    int dw = (c_out_idx % (D_out * H_out * W_out)) / (H_out * W_out);
    int dh = (c_out_idx % (H_out * W_out)) / W_out;
    int dw_in = dw * kernel_D;
    int dh_in = dh * kernel_H;
    int dw_out = dw + kernel_D;
    int dh_out = dh + kernel_H;
    int dw_in_start = dw_in;
    int dh_in_start = dh_in;
    int dw_in_end = dw_in_start + kernel_D;
    int dh_in_end = dh_in_start + kernel_H;

    float sum = 0.0f;
    for (int d = dw_in_start; d < dw_in_end; ++d) {
        for (int h = dh_in_start; h < dh_in_end; ++h) {
            for (int w = 0; w < kernel_W; ++w) {
                int d_in = d;
                int h_in = h;
                int w_in = w;
                int input_idx = batch_idx * C_in * D_in * H_in * W_in +
                               c_out * D_out * H_out * W_out * D_in * H_in * W_in +
                               d_in * H_in * W_in +
                               h_in * W_in +
                               w_in;
                sum += input[input_idx];
            }
        }
    }

    float avg = sum / (kernel_D * kernel_H * kernel_W);

    if (training) {
        float mean = avg;
        float var = avg * avg;
        atomicAdd(&running_mean[c_out], mean * momentum);
        atomicAdd(&running_var[c_out], var * momentum);
    }

    float inv_std = 1.0f / sqrtf(running_var[c_out] + eps);
    float bn_val = (avg - running_mean[c_out]) * inv_std * weight[c_out] + bias[c_out];
    output[batch_idx * C_out + c_out] = bn_val * scale_factor;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float scale_factor,
    float eps,
    float momentum,
    bool training
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int kernel_D = weight.size(2);
    int kernel_H = weight.size(3);
    int kernel_W = weight.size(4);

    int D_out = D_in * scale_factor;
    int H_out = H_in * scale_factor;
    int W_out = W_in * scale_factor;

    auto output = torch::empty({N, C_out}, input.options());

    int grid_size = N;
    int block_size = C_out * D_out * H_out * W_out;

    fused_conv_transpose_batchnorm_avgpool_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        output.data_ptr<float>(),
        N,
        C_in,
        C_out,
        D_in,
        H_in,
        W_in,
        D_out,
        H_out,
        W_out,
        kernel_D,
        kernel_H,
        kernel_W,
        scale_factor,
        eps,
        momentum,
        training
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float scale_factor,
    float eps,
    float momentum,
    bool training
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scale_factor, eps=1e-5, momentum=0.1):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size)
        self.scale_factor = scale_factor
        self.batch_norm = nn.BatchNorm3d(out_channels, eps=eps, momentum=momentum)
        self.global_avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias,
            self.batch_norm.running_mean,
            self.batch_norm.running_var,
            self.scale_factor,
            self.batch_norm.eps,
            self.batch_norm.momentum,
            self.training
        )