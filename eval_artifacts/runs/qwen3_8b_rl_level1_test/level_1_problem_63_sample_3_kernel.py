import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + Pooling + BatchNorm + GELU
source = """
#include <torch/extension.h>

__global__ void conv_transpose_pool_batchnorm_gelu_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    const float* running_mean,
    const float* running_var,
    const float* gamma,
    const float* beta,
    float* output,
    int N, int G, int C_in, int H_in, W_in,
    int C_out, H_out, W_out,
    int kernel_size, int stride, int padding, int dilation,
    float eps, float alpha, float scale_shift) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * G * C_out * H_out * W_out;
    if (idx >= total_elements) return;

    // Compute output indices
    int n = idx / (G * C_out * H_out * W_out);
    int g = (idx / (C_out * H_out * W_out)) % G;
    int c_out = (idx / (H_out * W_out)) % C_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    // Compute input indices
    int c_in = c_out % C_in;
    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in = h_in_start + kh;
        if (h_in < 0 || h_in >= H_in) continue;
        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_in = w_in_start + kw;
            if (w_in < 0 || w_in >= W_in) continue;
            
            int input_idx = n * G * C_in * H_in * W_in +
                            g * C_in * H_in * W_in +
                            c_in * H_in * W_in +
                            h_in * W_in +
                            w_in;
            sum += input[input_idx];
        }
    }

    float mean = running_mean[g * C_out + c_out];
    float var = running_var[g * C_out + c_out];
    float inv_std = rsqrtf(var + eps);
    float x = (sum - mean) * inv_std * gamma[c_out] + beta[c_out];
    x = 0.5f * (x + erff(x * alpha)) * scale_shift;

    int output_idx = n * G * C_out * H_out * W_out +
                     g * C_out * H_out * W_out +
                     c_out * H_out * W_out +
                     h_out * W_out +
                     w_out;
    output[output_idx] = x;
}

torch::Tensor conv_transpose_pool_batchnorm_gelu_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor gamma,
    torch::Tensor beta,
    int kernel_size,
    int stride,
    int padding,
    float eps,
    float alpha,
    float scale_shift) {
    
    int N = input.size(0);
    int G = input.size(1);
    int C_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int H_out = (H_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int W_out = (W_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    auto output = torch::empty({N, G, C_out, H_out, W_out}, input.options());

    int total_elements = N * G * C_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_pool_batchnorm_gelu_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        running_mean.const_data_ptr<float>(),
        running_var.const_data_ptr<float>(),
        gamma.const_data_ptr<float>(),
        beta.const_data_ptr<float>(),
        output.data_ptr<float>(),
        N, G, C_in, H_in, W_in,
        C_out, H_out, W_out,
        kernel_size, stride, padding, dilation,
        eps, alpha, scale_shift
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_pool_batchnorm_gelu_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor gamma,
    torch::Tensor beta,
    int kernel_size,
    int stride,
    int padding,
    float eps,
    float alpha,
    float scale_shift);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_pool_batchnorm_gelu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        self.bn = nn.BatchNorm2d(out_channels)
        self.gelu = nn.GELU()
        self.eps = 1e-5
        self.alpha = 1.0
        self.scale_shift = 1.0

    def forward(self, x):
        return conv_ext.conv_transpose_pool_batchnorm_gelu_cuda(
            x,
            self.conv2d.weight,
            self.conv2d.bias,
            self.bn.running_mean,
            self.bn.running_var,
            self.bn.weight,
            self.bn.bias,
            self.conv2d.kernel_size[0],
            self.conv2d.stride[0],
            self.conv2d.padding[0],
            self.eps,
            self.alpha,
            self.scale_shift
        )