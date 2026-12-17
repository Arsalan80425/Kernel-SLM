import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused Conv + BN + scaling
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_conv_bn_scale_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    const float* bn_weight,
    const float* bn_bias,
    const float* bn_running_mean,
    const float* bn_running_var,
    float eps,
    float scaling_factor,
    float* output,
    int N,
    int C_in,
    int H_in,
    int W_in,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int output_h,
    int output_w,
    int C_out,
    int spatial_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * output_h * output_w) return;

    int n = idx / (C_out * output_h * output_w);
    int c_out = (idx / (output_h * output_w)) % C_out;
    int h_out = (idx / output_w) % output_h;
    int w_out = idx % output_w;

    int h_in_start = h_out * stride_h;
    int w_in_start = w_out * stride_w;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        for (int kw = 0; kw < kernel_w; ++kw) {
            int h_in = h_in_start + kh;
            int w_in = w_in_start + kw;
            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                int c_in = (c_out * C_in) / C_out; // Simplified mapping
                int input_idx = n * C_in * H_in * W_in + c_in * H_in * W_in + h_in * W_in + w_in;
                sum += input[input_idx];
            }
        }
    }

    float mean = bn_running_mean[c_out];
    float var = bn_running_var[c_out];
    float inv_std = rsqrtf(var + eps);
    float normalized = (sum - mean) * inv_std;
    float scaled = normalized * bn_weight[c_out] + bn_bias[c_out];
    scaled *= scaling_factor;

    int output_idx = n * C_out * output_h * output_w + c_out * output_h * output_w + h_out * output_w + w_out;
    output[output_idx] = scaled;
}

torch::Tensor fused_conv_bn_scale_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor bn_weight,
    torch::Tensor bn_bias,
    torch::Tensor bn_running_mean,
    torch::Tensor bn_running_var,
    float eps,
    float scaling_factor,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w
) {
    auto output = torch::empty_like(input);
    int N = input.size(0);
    int C_out = weight.size(0);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int output_h = (H_in - kernel_h) / stride_h + 1;
    int output_w = (W_in - kernel_w) / stride_w + 1;
    int spatial_size = output_h * output_w;

    int num_blocks = (N * C_out * output_h * output_w + 255) / 256;
    fused_conv_bn_scale_kernel<<<num_blocks, 256>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        bn_weight.const_data_ptr<float>(),
        bn_bias.const_data_ptr<float>(),
        bn_running_mean.const_data_ptr<float>(),
        bn_running_var.const_data_ptr<float>(),
        eps,
        scaling_factor,
        output.mutable_data_ptr<float>(),
        N,
        input.size(1),
        H_in,
        W_in,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        output_h,
        output_w,
        C_out,
        spatial_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_bn_scale_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor bn_weight,
    torch::Tensor bn_bias,
    torch::Tensor bn_running_mean,
    torch::Tensor bn_running_var,
    float eps,
    float scaling_factor,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_bn_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bn = nn.BatchNorm2d(out_channels)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        kernel_h = self.conv.kernel_size[0]
        kernel_w = self.conv.kernel_size[1]
        stride_h = self.conv.stride[0]
        stride_w = self.conv.stride[1]
        return fused_ops.fused_conv_bn_scale_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.bn.weight,
            self.bn.bias,
            self.bn.running_mean,
            self.bn.running_var,
            self.bn.eps,
            self.scaling_factor,
            kernel_h,
            kernel_w,
            stride_h,
            stride_w
        )