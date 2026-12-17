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
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, mask));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_max(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_max(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = warp_reduce_max((lane_id < num_warps) ? shm[lane_id] : -INFINITY);
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_sum(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = warp_reduce_sum((lane_id < num_warps) ? shm[lane_id] : 0.0f);
    return v;
}

__global__ void fused_conv_groupnorm_tanh_hardswish_res_logsumexp_kernel(
    const float* input, const float* weight, const float* bias, const float* gamma, const float* beta,
    float* output, int N, int C, int H, int W, int kernel_h, int kernel_w, int stride_h, int stride_w,
    int padding_h, int padding_w, int dilation_h, int dilation_w, int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * H * W;
    if (idx >= total_elements) return;

    int n = idx / (C * H * W);
    int remainder = idx % (C * H * W);
    int c = remainder / (H * W);
    remainder %= (H * W);
    int h = remainder / W;
    int w = remainder % W;

    int group_size = C / groups;
    int group_idx = c / group_size;
    int group_c_start = group_idx * group_size;
    int group_c_end = group_c_start + group_size;

    float max_val = -INFINITY;
    for (int i = h; i < h + kernel_h; i += stride_h) {
        for (int j = w; j < w + kernel_w; j += stride_w) {
            int input_idx = n * C * H * W + group_c_start * H * W + i * W + j;
            float val = input[input_idx];
            max_val = fmaxf(max_val, val);
        }
    }
    float max_val_block = block_reduce_max(max_val);

    float sum_val = 0.0f;
    for (int i = h; i < h + kernel_h; i += stride_h) {
        for (int j = w; j < w + kernel_w; j += stride_w) {
            int input_idx = n * C * H * W + group_c_start * H * W + i * W + j;
            sum_val += input[input_idx];
        }
    }
    float sum_val_block = block_reduce_sum(sum_val);

    float mean = sum_val_block / kernel_h / kernel_w;
    float variance = (sum_val_block * sum_val_block) / (kernel_h * kernel_w) - mean * mean;
    float inv_std = rsqrtf(variance + 1e-5);

    float x_norm = (input[idx] - mean) * inv_std;

    float x_tanh = tanhf(x_norm);
    float x_hard_swish = x_tanh * fmaxf(0.0f, fminf(x_tanh + 3.0f, 6.0f)) / 6.0f;

    float x_res = input[idx] + x_hard_swish;

    int output_idx = n * C * H * W + c * H * W + h * W + w;
    atomicMax(&output[output_idx], x_res);
    atomicAdd(&output[output_idx + C * H * W], x_res);
}

torch::Tensor fused_conv_groupnorm_tanh_hardswish_res_logsumexp_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor gamma, torch::Tensor beta,
    int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w,
    int dilation_h, int dilation_w, int groups
) {
    auto output = torch::empty_like(input);
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int block_size = 256;
    int grid_size = (N * C * H * W + block_size - 1) / block_size;

    fused_conv_groupnorm_tanh_hardswish_res_logsumexp_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
        gamma.data_ptr<float>(), beta.data_ptr<float>(), output.data_ptr<float>(),
        N, C, H, W, kernel_h, kernel_w, stride_h, stride_w, padding_h, padding_w,
        dilation_h, dilation_w, groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_groupnorm_tanh_hardswish_res_logsumexp_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor gamma, torch::Tensor beta,
    int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w,
    int dilation_h, int dilation_w, int groups
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_groupnorm_tanh_hardswish_res_logsumexp_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, groups, eps=1e-5):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.group_norm = nn.GroupNorm(groups, out_channels, eps=eps)
        self.tanh = nn.Tanh()
        self.hard_swish = nn.Hardswish()

    def forward(self, x):
        kernel_h, kernel_w = self.conv.kernel_size
        stride_h, stride_w = self.conv.stride
        padding_h, padding_w = self.conv.padding
        dilation_h, dilation_w = self.conv.dilation
        groups = self.group_norm.num_groups
        gamma = self.group_norm.weight
        beta = self.group_norm.bias
        
        return fused_ops.fused_conv_groupnorm_tanh_hardswish_res_logsumexp_cuda(
            x, self.conv.weight, self.conv.bias, gamma, beta, kernel_h, kernel_w,
            stride_h, stride_w, padding_h, padding_w, dilation_h, dilation_w, groups
        )