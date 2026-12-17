```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_kernel(const float* input, float* output, const float* weight, const float* bias, 
                                          int N, int C_in, int D_in, H_in, W_in, 
                                          int C_out, int kernel_D, kernel_H, kernel_W,
                                          int stride_D, stride_H, stride_W,
                                          int pad_D, pad_H, pad_W,
                                          int output_D, output_H, output_W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * output_D * output_H * output_W) return;

    int n = idx / (C_out * output_D * output_H * output_W);
    int remaining = idx % (C_out * output_D * output_H * output_W);
    int c_out = remaining / (output_D * output_H * output_W);
    remaining %= (output_D * output_H * output_W);
    int d_out = remaining / (output_H * output_W);
    remaining %= (output_H * output_W);
    int h_out = remaining / output_W;
    int w_out = remaining % output_W;

    int d_start = d_out * stride_D - pad_D;
    int h_start = h_out * stride_H - pad_H;
    int w_start = w_out * stride_W - pad_W;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_D; ++kd) {
        int d_in = d_start + kd;
        if (d_in < 0 || d_in >= D_in) continue;

        for (int kh = 0; kh < kernel_H; ++kh) {
            int h_in = h_start + kh;
            if (h_in < 0 || h_in >= H_in) continue;

            for (int kw = 0; kw < kernel_W; ++kw) {
                int w_in = w_start + kw;
                if (w_in < 0 || w_in >= W_in) continue;

                int input_idx = n * C_in * D_in * H_in * W_in +
                                (d_in * H_in * W_in + h_in * W_in + w_in) * C_in +
                                c_in;
                sum += input[input_idx];
            }
        }
    }

    int output_idx = n * C_out * output_D * output_H * output_W +
                     c_out * output_D * output_H * output_W +
                     d_out * output_H * output_W +
                     h_out * output_W +
                     w_out;
    output[output_idx] = sum * weight[c_out * C_in + c_in] + bias[c_out];
}

__global__ void fused_batchnorm_kernel(float* input, const float* weight, const float* bias, 
                                      const float* running_mean, const float* running_var, 
                                      float eps, int N, int C, int D, H, W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * D * H * W) return;

    int c = (idx / (D * H * W)) % C;
    float x = input[idx];
    float inv_std = rsqrtf(running_var[c] + eps);
    input[idx] = (x - running_mean[c]) * inv_std * weight[c] + bias[c];
}

__global__ void fused_avgpool_kernel(const float* input, float* output, int N, int C, int D_in, H_in, W_in) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C) return;
    int n = idx / C;
    int c = idx % C;
    output[idx] = input[n * C * D_in * H_in * W_in + c * D_in * H_in * W_in] / (D_in * H_in * W_in);
}

torch::Tensor fused_conv_transpose_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                      int kernel_size, int stride, int padding) {
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);
    int C_out = weight.size(0);
    int kernel_D = kernel_size;
    int kernel_H = kernel_size;
    int kernel_W = kernel_size;
    int stride_D = stride;
    int stride_H = stride;
    int stride_W = stride;
    int pad_D = padding;
    int pad_H = padding;
    int pad_W = padding;
    int output_D = (D_in + 2 * pad_D - kernel_D) / stride_D + 1;
    int output_H = (H_in + 2 * pad_H - kernel_H) / stride_H + 1;
    int output_W = (W_in + 2 * pad_W - kernel_W) / stride_W + 1;

    torch::Tensor output = torch::empty({N, C_out, output_D, output_H, output_W}, input.options());
    int threads_per_block = 256;
    int blocks = (N * C_out * output_D * output_H * output_W + threads_per_block - 1) / threads_per_block;
    fused_conv_transpose_kernel<<<blocks, threads_per_block>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
        N, C_in, D_in, H_in, W_in, C_out, kernel_D, kernel_H, kernel_W,
        stride_D, stride_H, stride_W, pad_D, pad_H, pad_W, output_D, output_H, output_W
    );
    return output;
}

torch::Tensor fused_batchnorm_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                   torch::Tensor running_mean, torch::Tensor running_var, float eps) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);
    torch::Tensor output = torch::empty_like(input);
    int threads_per_block = 256;
    int blocks = (N * C * D * H * W + threads_per_block - 1) / threads_per_block;
    fused_batchnorm_kernel<<<blocks, threads_per_block>>>(
        output.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
        running_mean.data_ptr<float>(), running_var.data_ptr<float>(), eps, N, C, D, H, W
    );
    return output;
}

torch::Tensor fused_avgpool_cuda(torch::Tensor input) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);
    torch::Tensor output = torch::empty({N, C}, input.options());
    int threads_per_block = 256;
    int blocks = (N * C + threads_per_block - 1) / threads_per_block;
    fused_avgpool_kernel<<<blocks, threads_per_block>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), N, C, D, H, W
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                      int kernel_size, int stride, int padding);
torch::Tensor fused_batchnorm_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                   torch::Tensor running_mean, torch::Tensor running_var, float eps);
torch::Tensor fused_avgpool_cuda(torch::Tensor input);
"""

fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_cuda', 'fused_batchnorm_cuda', 'fused_avgpool_cuda'],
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
        x = fused_ops.fused_conv_transpose_cuda(x, self.conv_transpose.weight, self.conv_trans