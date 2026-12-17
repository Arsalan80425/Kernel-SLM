import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused ConvTranspose3d + ReLU + GroupNorm
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>
#include <cudnn.h>

#define WARP_SIZE 32

// Fused ConvTranspose3d + ReLU + GroupNorm CUDA kernel
__global__ void conv_transpose_relu_groupnorm_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int B, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int dilation_d, int dilation_h, int dilation_w,
    int groups,
    int num_groups,
    int C_out_per_group
) {
    const int n = blockIdx.x;
    const int c_out = blockIdx.y;
    const int d_out = blockIdx.z;
    const int h_out = threadIdx.x;
    const int w_out = threadIdx.y;

    // Calculate input spatial indices
    int d_in = (d_out - padding_d) / stride_d;
    int h_in = (h_out - padding_h) / stride_h;
    int w_in = (w_out - padding_w) / stride_w;

    // Calculate output channel within group
    int c_out_in_group = c_out % C_out_per_group;
    int c_in_in_group = c_out_in_group * (C_in / num_groups);

    // Calculate input channel index
    int c_in = (c_out / C_out_per_group) * (C_in / num_groups) + c_in_in_group;

    // Calculate window start indices
    int d_start = d_out * stride_d - padding_d;
    int h_start = h_out * stride_h - padding_h;
    int w_start = w_out * stride_w - padding_w;

    // Apply dilation
    d_start += (d_out % stride_d) * dilation_d;
    h_start += (h_out % stride_h) * dilation_h;
    w_start += (w_out % stride_w) * dilation_w;

    // Calculate window end indices
    int d_end = d_start + kernel_d * dilation_d;
    int h_end = h_start + kernel_h * dilation_h;
    int w_end = w_start + kernel_w * dilation_w;

    // Clamp indices to valid range
    d_start = max(0, d_start);
    d_end = min(d_start + kernel_d * dilation_d, D_in);
    h_start = max(0, h_start);
    h_end = min(h_start + kernel_h * dilation_h, H_in);
    w_start = max(0, w_start);
    w_end = min(w_start + kernel_w * dilation_w, W_in);

    // Calculate window extent
    int d_size = d_end - d_start;
    int h_size = h_end - h_start;
    int w_size = w_end - w_start;

    // Calculate sum of weighted input and sum of squares
    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int kd = d_start; kd < d_end; kd += blockDim.x) {
        for (int kh = h_start; kh < h_end; kh += blockDim.y) {
            for (int kw = w_start; kw < w_end; kw += blockDim.z) {
                int idx = (kd - d_start) * kernel_h * kernel_w + (kh - h_start) * kernel_w + (kw - w_start);
                float val = input[(n * C_in + c_in) * D_in * H_in * W_in + kd * H_in * W_in + kh * W_in + kw];
                sum += val * weight[idx];
                sum_sq += val * val;
            }
        }
    }

    // Apply ReLU and group norm
    float eps = 1e-5;
    float mean = sum / (d_size * h_size * w_size);
    float var = (sum_sq / (d_size * h_size * w_size)) - (mean * mean);
    float inv_std = rsqrtf(var + eps);

    output[(n * C_out + c_out) * D_out * H_out * W_out + d_out * H_out * W_out + h_out * W_out + w_out] =
        (sum * inv_std + bias[c_out_in_group]) * (fmaxf(0.0f, mean));
}

torch::Tensor conv_transpose_relu_groupnorm_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int dilation_d, int dilation_h, int dilation_w,
    int groups,
    int num_groups,
    int C_out_per_group
) {
    auto input_s = input.sizes();
    auto weight_s = weight.sizes();
    auto bias_s = bias.sizes();

    int B = input_s[0];
    int C_in = input_s[1];
    int D_in = input_s[2];
    int H_in = input_s[3];
    int W_in = input_s[4];

    int C_out = weight_s[0];
    int D_out = (D_in - 1) * stride_d + kernel_d - 2 * padding_d;
    int H_out = (H_in - 1) * stride_h + kernel_h - 2 * padding_h;
    int W_out = (W_in - 1) * stride_w + kernel_w - 2 * padding_w;

    auto output = torch::empty({B, C_out, D_out, H_out, W_out}, input.options());

    dim3 grid(B, C_out);
    dim3 block(16, 16);

    conv_transpose_relu_groupnorm_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        B, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        dilation_d, dilation_h, dilation_w,
        groups,
        num_groups,
        C_out_per_group
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_relu_groupnorm_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int dilation_d, int dilation_h, int dilation_w,
    int groups,
    int num_groups,
    int C_out_per_group
);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_relu_groupnorm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, groups, bias=False):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, bias=bias)
        self.relu = nn.ReLU()
        self.group_norm = nn.GroupNorm(num_groups=groups, num_channels=out_channels)

    def forward(self, x):
        kernel_d, kernel_h, kernel_w = self.conv_transpose.kernel_size
        stride_d, stride_h, stride_w = self.conv_transpose.stride
        padding_d, padding_h, padding_w = self.conv_transpose.padding
        dilation_d, dilation_h, dilation_w = self.conv_transpose.dilation
        groups = self.conv_transpose.groups
        num_groups = self.group_norm.num_groups
        C_out_per_group = self.group_norm.num_channels // num_groups

        return conv_ext.conv_transpose_relu_groupnorm_cuda(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias if self.conv_transpose.bias is not None else torch.empty(0),
            kernel_d, kernel_h, kernel_w,
            stride_d, stride_h, stride_w,
            padding_d, padding_h, padding_w,
            dilation_d, dilation_h, dilation_w,
            groups,
            num_groups,
            C_out_per_group
        )