import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, mask));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_max(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_max(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : -INFINITY;
    if (wid == 0) {
        val = warp_reduce_max(val);
    }
    return val;
}

__global__ void conv_group_norm_scale_maxpool_clamp_kernel(
    const float* input, float* output,
    int B, int C, int H, int W,
    int kernel_size, int stride, int padding,
    int num_groups, int group_size,
    const float* scale,
    int maxpool_kernel, int maxpool_stride, int maxpool_padding,
    float clamp_min, float clamp_max
) {
    int n = blockIdx.x;
    if (n >= B) return;

    int c = blockIdx.y;
    if (c >= C) return;

    int h_out = (H + 2 * padding - kernel_size) / stride + 1;
    int w_out = (W + 2 * padding - kernel_size) / stride + 1;

    int h = threadIdx.x;
    int w = threadIdx.y;

    if (h >= h_out || w >= w_out) return;

    // Convolution
    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_start = h * stride - padding + kh;
        if (h_start < 0 || h_start >= H) continue;
        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_start = w * stride - padding + kw;
            if (w_start < 0 || w_start >= W) continue;
            for (int i = 0; i < C; ++i) {
                int input_idx = n * C * H * W + i * H * W + h_start * W + w_start;
                sum += input[input_idx];
            }
        }
    }

    // GroupNorm
    float mean = sum / (C * kernel_size * kernel_size);
    float var = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_start = h * stride - padding + kh;
        if (h_start < 0 || h_start >= H) continue;
        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_start = w * stride - padding + kw;
            if (w_start < 0 || w_start >= W) continue;
            for (int i = 0; i < C; ++i) {
                int input_idx = n * C * H * W + i * H * W + h_start * W + w_start;
                var += (input[input_idx] - mean) * (input[input_idx] - mean);
            }
        }
    }
    var /= (C * kernel_size * kernel_size);
    float inv_std = 1.0f / sqrtf(var + 1e-5);

    // Scale and Clamp
    float scaled = (input[n * C * H * W + c * H * W + h * W + w] - mean) * inv_std * scale[c];
    scaled = fmaxf(clamp_min, fminf(scaled, clamp_max));
    output[n * C * h_out * w_out + c * h_out * w_out + h * w_out + w] = scaled;
}

__global__ void maxpool_kernel(
    const float* input, float* output,
    int B, int C, int H, int W,
    int kernel, int stride, int padding,
    int H_out, int W_out
) {
    int n = blockIdx.x;
    int c = blockIdx.y;
    if (n >= B || c >= C) return;

    int h = threadIdx.x;
    int w = threadIdx.y;

    if (h >= H_out || w >= W_out) return;

    float max_val = -INFINITY;
    for (int kh = 0; kh < kernel; ++kh) {
        int h_start = h * stride - padding + kh;
        if (h_start < 0 || h_start >= H) continue;
        for (int kw = 0; kw < kernel; ++kw) {
            int w_start = w * stride - padding + kw;
            if (w_start < 0 || w_start >= W) continue;
            int input_idx = n * C * H * W + c * H * W + h_start * W + w_start;
            max_val = fmaxf(max_val, input[input_idx]);
        }
    }
    output[n * C * H_out * W_out + c * H_out * W_out + h * W_out + w] = max_val;
}

torch::Tensor conv_group_norm_scale_maxpool_clamp_cuda(
    torch::Tensor input, int kernel_size, int stride, int padding,
    int num_groups, int group_size,
    torch::Tensor scale,
    int maxpool_kernel, int maxpool_stride, int maxpool_padding,
    float clamp_min, float clamp_max
) {
    int B = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int H_out = (H + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({B, C, H_out, W_out}, input.options());

    dim3 grid(B, C);
    dim3 block(32, 32);

    conv_group_norm_scale_maxpool_clamp_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        B, C, H, W,
        kernel_size, stride, padding,
        num_groups, group_size,
        scale.data_ptr<float>(),
        maxpool_kernel, maxpool_stride, maxpool_padding,
        clamp_min, clamp_max
    );

    return output;
}

torch::Tensor maxpool_cuda(
    torch::Tensor input, int kernel, int stride, int padding
) {
    int B = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int H_out = (H + 2 * padding - kernel) / stride + 1;
    int W_out = (W + 2 * padding - kernel) / stride + 1;

    auto output = torch::empty({B, C, H_out, W_out}, input.options());

    dim3 grid(B, C);
    dim3 block(H_out, W_out);

    maxpool_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        B, C, H, W,
        kernel, stride, padding,
        H_out, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_group_norm_scale_maxpool_clamp_cuda(torch::Tensor input, int kernel_size, int stride, int padding,
    int num_groups, int group_size, torch::Tensor scale,
    int maxpool_kernel, int maxpool_stride, int maxpool_padding,
    float clamp_min, float clamp_max);

torch::Tensor maxpool_cuda(torch::Tensor input, int kernel, int stride, int padding);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_group_norm_scale_maxpool_clamp_cuda', 'maxpool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups, scale_shape, maxpool_kernel_size, clamp_min, clamp_max):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.group_norm = nn.GroupNorm(num_groups, out_channels)
        self.scale = nn.Parameter(torch.ones(scale_shape))
        self.maxpool = nn.MaxPool2d(kernel_size=maxpool_kernel_size)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        kernel_size = self.conv.kernel_size[0]
        stride = self.conv.stride[0]
        padding = self.conv.padding[0]
        num_groups = self.group_norm.num_groups
        group_size = self.group_norm.num_channels // num_groups
        maxpool_kernel = self.maxpool.kernel_size[0]
        maxpool_stride = self.maxpool.stride[0]
        maxpool_padding = self.maxpool.padding[0]

        x = custom_ops.conv_group_norm_scale_maxpool_clamp_cuda(
            x, kernel_size, stride, padding,
            num_groups, group_size,
            self.scale,
            maxpool_kernel, maxpool_stride, maxpool_padding,
            self.clamp_min, self.clamp_max
        )
        return x