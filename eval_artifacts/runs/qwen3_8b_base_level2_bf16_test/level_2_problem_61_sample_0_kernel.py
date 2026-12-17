import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 3D ConvTranspose with ReLU and GroupNorm
triton_code = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 16
#define GROUP_SIZE 8

template <typename scalar_t>
__global__ void conv_transpose_kernel(
    const scalar_t* __restrict__ input,
    scalar_t* __restrict__ output,
    int64_t in_channels,
    int64_t out_channels,
    int64_t kernel_size,
    int64_t batch_size,
    int64_t D, int64_t H, int64_t W,
    int64_t out_D, int64_t out_H, int64_t out_W,
    int64_t group_size,
    int64_t stride,
    int64_t padding,
    int64_t dilation
) {
    int64_t batch_idx = blockIdx.z;
    int64_t group_idx = blockIdx.y % group_size;
    int64_t out_channel_idx = blockIdx.x % out_channels;
    int64_t in_channel_idx = (blockIdx.x / out_channels) * in_channels;

    int64_t out_d = threadIdx.z;
    int64_t out_h = threadIdx.y;
    int64_t out_w = threadIdx.x;

    int64_t in_d = out_d - (kernel_size - 1) * dilation - padding;
    int64_t in_h = out_h - (kernel_size - 1) * dilation - padding;
    int64_t in_w = out_w - (kernel_size - 1) * dilation - padding;

    int64_t in_d_start = in_d;
    int64_t in_d_end = in_d + kernel_size * dilation;
    int64_t in_h_start = in_h;
    int64_t in_h_end = in_h + kernel_size * dilation;
    int64_t in_w_start = in_w;
    int64_t in_w_end = in_w + kernel_size * dilation;

    scalar_t val = 0;
    for (int64_t kd = in_d_start; kd < in_d_end; kd += dilation) {
        for (int64_t kh = in_h_start; kh < in_h_end; kh += dilation) {
            for (int64_t kw = in_w_start; kw < in_w_end; kw += dilation) {
                int64_t in_idx = (batch_idx * in_channels + in_channel_idx) +
                                 (kd * H * W + kh * W + kw);
                val += input[in_idx];
            }
        }
    }

    output[batch_idx * out_channels * out_D * out_H * out_W + out_channel_idx * out_D * out_H * out_W +
           out_d * out_H * out_W + out_h * out_W + out_w] = val;
}

template <typename scalar_t>
__global__ void group_norm_kernel(
    scalar_t* __restrict__ input,
    scalar_t* __restrict__ output,
    int64_t num_groups,
    int64_t channels_per_group,
    int64_t D, int64_t H, int64_t W,
    int64_t batch_size
) {
    int64_t batch_idx = blockIdx.z;
    int64_t group_idx = blockIdx.y % num_groups;
    int64_t channel_idx = blockIdx.x % channels_per_group;
    int64_t in_channel_idx = (blockIdx.x / channels_per_group) * channels_per_group + channel_idx;

    int64_t d = threadIdx.z;
    int64_t h = threadIdx.y;
    int64_t w = threadIdx.x;

    int64_t idx = batch_idx * num_groups * channels_per_group * D * H * W +
                  group_idx * channels_per_group * D * H * W +
                  in_channel_idx * D * H * W +
                  d * H * W + h * W + w;

    scalar_t val = input[idx];
    output[idx] = val;
}

template <typename scalar_t>
__global__ void relu_kernel(
    scalar_t* __restrict__ input,
    scalar_t* __restrict__ output,
    int64_t D, int64_t H, int64_t W,
    int64_t batch_size,
    int64_t channels
) {
    int64_t batch_idx = blockIdx.z;
    int64_t channel_idx = blockIdx.x;
    int64_t d = threadIdx.z;
    int64_t h = threadIdx.y;
    int64_t w = threadIdx.x;

    int64_t idx = batch_idx * channels * D * H * W +
                  channel_idx * D * H * W +
                  d * H * W + h * W + w;

    output[idx] = max(input[idx], (scalar_t)0);
}
"""

# Load the Triton kernels
model_new = load_inline(
    name="model_new",
    cpp_sources=[],
    cuda_sources=[triton_code],
    functions=[
        "conv_transpose_kernel",
        "group_norm_kernel",
        "relu_kernel"
    ],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, groups, bias=False):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.groups = groups
        self.bias = bias
        self.stride = 1
        self.padding = 1
        self.dilation = 1

    def forward(self, x):
        # Convert to BF16
        x = x.to(torch.bfloat16)
        batch_size, in_channels, D, H, W = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        groups = self.groups
        stride = self.stride
        padding = self.padding
        dilation = self.dilation

        # Compute output dimensions
        out_D = (D - 1) * stride + kernel_size
        out_H = (H - 1) * stride + kernel_size
        out_W = (W - 1) * stride + kernel_size

        # Allocate output
        output = torch.empty(
            batch_size, out_channels, out_D, out_H, out_W,
            dtype=torch.bfloat16, device=x.device
        )

        # Launch ConvTranspose kernel
        grid = (out_channels, groups, batch_size)
        model_new.conv_transpose_kernel[grid](
            x,
            output,
            torch.tensor(self.in_channels, device=x.device),
            torch.tensor(self.out_channels, device=x.device),
            torch.tensor(self.kernel_size, device=x.device),
            torch.tensor(batch_size, device=x.device),
            torch.tensor(D, device=x.device),
            torch.tensor(H, device=x.device),
            torch.tensor(W, device=x.device),
            torch.tensor(out_D, device=x.device),
            torch.tensor(out_H, device=x.device),
            torch.tensor(out_W, device=x.device),
            torch.tensor(self.groups, device=x.device),
            torch.tensor(self.stride, device=x.device),
            torch.tensor(self.padding, device=x.device),
            torch.tensor(self.dilation, device=x.device)
        )

        # Launch ReLU kernel
        grid = (out_channels, batch_size, 1)
        model_new.relu_kernel[grid](
            output,
            output,
            torch.tensor(out_D, device=x.device),
            torch.tensor(out_H, device=x.device),
            torch.tensor(out_W, device=x.device),
            torch.tensor(batch_size, device=x.device),
            torch.tensor(out_channels, device=x.device)
        )

        # Launch GroupNorm kernel
        grid = (out_channels, groups, batch_size)
        model_new.group_norm_kernel[grid](
            output,
            output,
            torch.tensor(self.groups, device=x.device),
            torch.tensor(out_channels // self.groups, device=x.device),
            torch.tensor(out_D, device=x.device),
            torch.tensor(out_H, device=x.device),
            torch.tensor(out_W, device=x.device),
            torch.tensor(batch_size, device=x.device)
        )

        return output