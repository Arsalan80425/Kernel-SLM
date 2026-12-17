import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for fused operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, mask));
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
    }
    return v;
}

__global__ void fused_kernel(
    const float* __restrict__ input,
    const float* __restrict__ bias,
    const float* __restrict__ scale,
    float* __restrict__ output,
    int N, int C, int H, int W,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int pad_h, int pad_w,
    int dilation_h, int dilation_w
) {
    int output_idx = blockIdx.x;
    int n = output_idx / (C * H * W);
    int remainder = output_idx % (C * H * W);
    int c = remainder / (H * W);
    remainder = remainder % (H * W);
    int h_out = remainder / W;
    int w_out = remainder % W;

    int h_in_start = h_out * stride_h - pad_h;
    int w_in_start = w_out * stride_w - pad_w;

    float max_val = -INFINITY;
    float sum_val = 0.0f;

    for (int h_in = h_in_start; h_in < h_in_start + kernel_h * dilation_h; h_in += dilation_h) {
        for (int w_in = w_in_start; w_in < w_in_start + kernel_w * dilation_w; w_in += dilation_w) {
            int input_idx = n * C * H * W + c * H * W + h_in * W + w_in;
            if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                float val = input[input_idx];
                val += bias[c];
                val *= scale[c];
                val = 1.0f / (1.0f + expf(-val));
                max_val = fmaxf(max_val, val);
                sum_val += val;
            }
        }
    }

    float warp_max = warp_reduce_max(max_val);
    float warp_sum = warp_reduce_sum(sum_val);

    __shared__ float max_shared[WARP_SIZE];
    __shared__ float sum_shared[WARP_SIZE];

    if (threadIdx.x % WARP_SIZE == 0) {
        max_shared[threadIdx.x / WARP_SIZE] = warp_max;
        sum_shared[threadIdx.x / WARP_SIZE] = warp_sum;
    }
    __syncthreads();

    float group_max = -INFINITY;
    float group_sum = 0.0f;

    for (int i = 0; i < blockDim.x / WARP_SIZE; ++i) {
        group_max = fmaxf(group_max, max_shared[i]);
        group_sum += sum_shared[i];
    }

    if (threadIdx.x % WARP_SIZE == 0) {
        max_shared[threadIdx.x / WARP_SIZE] = warp_reduce_max(group_max);
        sum_shared[threadIdx.x / WARP_SIZE] = warp_reduce_sum(group_sum);
    }
    __syncthreads();

    if (threadIdx.x % WARP_SIZE == 0) {
        float final_max = max_shared[0];
        float final_sum = sum_shared[0];
        float mean = final_sum / final_max;
        float var = (final_sum / final_max) - (final_sum / final_max) * (final_sum / final_max);
        float inv_std = rsqrtf(var + 1e-5);
        output[output_idx] = (final_max - mean) * inv_std;
    }
}

torch::Tensor fused_cuda(
    torch::Tensor input,
    torch::Tensor bias,
    torch::Tensor scale,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w
) {
    auto output = torch::empty_like(input);
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int output_size = N * C * (H - kernel_h + 1) * (W - kernel_w + 1);

    dim3 grid(output_size);
    dim3 block(256);

    fused_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        scale.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, H, W,
        kernel_h, kernel_w,
        stride_h, stride_w,
        pad_h, pad_w,
        dilation_h, dilation_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_cuda(torch::Tensor input, torch::Tensor bias, torch::Tensor scale, int kernel_h, int kernel_w, int stride_h, int stride_w, int pad_h, int pad_w, int dilation_h, int dilation_w);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups, bias_shape, scale_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scale = nn.Parameter(torch.randn(scale_shape))
        self.group_norm = nn.GroupNorm(num_groups, out_channels)

    def forward(self, x):
        return fused_ops.fused_cuda(
            x,
            self.bias,
            self.scale,
            self.conv.kernel_size[0],
            self.conv.kernel_size[1],
            self.conv.stride[0],
            self.conv.stride[1],
            self.conv.padding[0],
            self.conv.padding[1],
            self.conv.dilation[0],
            self.conv.dilation[1]
        )