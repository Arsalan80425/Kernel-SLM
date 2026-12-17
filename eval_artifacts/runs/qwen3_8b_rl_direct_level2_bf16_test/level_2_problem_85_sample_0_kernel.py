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

__global__ void group_norm_kernel(const float* input, float* output, const float* gamma, const float* beta, int N, int C, int H, int W, int G, int C_per_group) {
    int n = blockIdx.x;
    int g = blockIdx.y;
    int c_start = g * C_per_group;
    int c_end = c_start + C_per_group;

    int tid = threadIdx.x;
    int H_idx = tid / W;
    int W_idx = tid % W;

    float sum_sq = 0.0f;
    for (int c = c_start; c < c_end; ++c) {
        int input_idx = n * C * H * W + c * H * W + H_idx * W + W_idx;
        float val = input[input_idx];
        sum_sq += val * val;
    }

    float mean = sum_sq / (C_per_group * H * W);
    float inv_std = rsqrtf(sum_sq / (C_per_group * H * W) + 1e-5f);

    for (int c = c_start; c < c_end; ++c) {
        int input_idx = n * C * H * W + c * H * W + H_idx * W + W_idx;
        float val = input[input_idx];
        float normalized = (val - mean) * inv_std;
        output[input_idx] = normalized * gamma[c] + beta[c];
    }
}

__global__ void clamp_kernel(const float* input, float* output, float min_val, float max_val, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = fmaxf(fminf(input[idx], max_val), min_val);
    }
}

torch::Tensor group_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, int num_groups) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int G = num_groups;
    int C_per_group = C / G;

    auto output = torch::empty_like(input);
    dim3 grid(N, G);
    dim3 block(32);
    group_norm_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        N, C, H, W, G, C_per_group
    );
    return output;
}

torch::Tensor clamp_cuda(torch::Tensor input, float min_val, float max_val) {
    int size = input.numel();
    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    auto output = torch::empty_like(input);
    clamp_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        min_val,
        max_val,
        size
    );
    return output;
}
"""

cpp_src = """
torch::Tensor group_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, int num_groups);
torch::Tensor clamp_cuda(torch::Tensor input, float min_val, float max_val);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['group_norm_cuda', 'clamp_cuda'],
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
        x = self.conv(x)
        x = custom_ops.group_norm_cuda(x, self.scale, self.group_norm.bias, self.group_norm.num_groups)
        x = x * self.scale
        x = self.maxpool(x)
        x = custom_ops.clamp_cuda(x, self.clamp_min, self.clamp_max)
        return x