import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused Conv2d + BatchNorm + Scale
source = """
#include <torch/extension.h>
#include <cmath>

__global__ void fused_conv_bn_scale_kernel(
    const float* input,
    const float* conv_weight,
    const float* conv_bias,
    const float* bn_weight,
    const float* bn_bias,
    const float* bn_running_mean,
    const float* bn_running_var,
    float scaling_factor,
    float* output,
    int N, int C_in, int H_in, int W_in,
    int K, int H_out, int W_out,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int kernel_h, int kernel_w,
    int conv_stride_h, int conv_stride_w,
    int kernel_volume
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    // Decompose index into N, c_out, h_out, w_out
    int c_out = (idx / H_out / W_out) % C_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;
    int n = idx / (C_out * H_out * W_out);

    // Calculate input window start positions
    int h_in_start = h_out * conv_stride_h - padding_h;
    int w_in_start = w_out * conv_stride_w - padding_w;

    // Compute sum of input * weight
    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        for (int kw = 0; kw < kernel_w; ++kw) {
            int h_in = h_in_start + kh;
            int w_in = w_in_start + kw;
            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                int input_idx = n * C_in * H_in * W_in +
                                c_in * H_in * W_in +
                                h_in * W_in +
                                w_in;
                sum += input[input_idx] * conv_weight[kh * kernel_w + kw];
            }
        }
    }

    // Apply convolution bias, batch norm, and scaling
    sum += conv_bias[c_out];
    float inv_std = rsqrtf(bn_running_var[c_out] + 1e-5f);
    float bn_out = (sum - bn_running_mean[c_out]) * inv_std * bn_weight[c_out] + bn_bias[c_out];
    output[idx] = bn_out * scaling_factor;
}

torch::Tensor fused_conv_bn_scale_cuda(
    torch::Tensor input,
    torch::Tensor conv_weight,
    torch::Tensor conv_bias,
    torch::Tensor bn_weight,
    torch::Tensor bn_bias,
    torch::Tensor bn_running_mean,
    torch::Tensor bn_running_var,
    float scaling_factor,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w
) {
    // Get input dimensions
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = conv_weight.size(0);
    int H_out = (H_in + 2 * padding_h - kernel_h) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - kernel_w) / stride_w + 1;

    // Create output tensor
    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    // Launch kernel
    int num_elements = N * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_conv_bn_scale_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        conv_weight.const_data_ptr<float>(),
        conv_bias.const_data_ptr<float>(),
        bn_weight.const_data_ptr<float>(),
        bn_bias.const_data_ptr<float>(),
        bn_running_mean.const_data_ptr<float>(),
        bn_running_var.const_data_ptr<float>(),
        scaling_factor,
        output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        kernel_h, kernel_w,
        H_out, W_out,
        stride_h, stride_w,
        padding_h, padding_w,
        kernel_h, kernel_w,
        conv_stride_h, conv_stride_w,
        kernel_h * kernel_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_bn_scale_cuda(
    torch::Tensor input,
    torch::Tensor conv_weight,
    torch::Tensor conv_bias,
    torch::Tensor bn_weight,
    torch::Tensor bn_bias,
    torch::Tensor bn_running_mean,
    torch::Tensor bn_running_var,
    float scaling_factor,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w
);
"""

# Compile and load the CUDA extension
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
        return fused_ops.fused_conv_bn_scale_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.bn.weight,
            self.bn.bias,
            self.bn.running_mean,
            self.bn.running_var,
            self.scaling_factor,
            self.conv.kernel_size[0],
            self.conv.kernel_size[1],
            self.conv.stride[0],
            self.conv.stride[1],
            self.conv.padding[0],
            self.conv.padding[1]
        )