import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused operations
source = """
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cublasLt.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, mask));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_max(float val) {
    const int num_warps = blockDim.x / WARP_SIZE;
    val = warp_reduce_max(val);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = val;
    }
    __syncthreads();
    val = (lane_id < num_warps) ? shm[lane_id] : -INFINITY;
    val = warp_reduce_max(val);
    return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    const int num_warps = blockDim.x / WARP_SIZE;
    val = warp_reduce_sum(val);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = val;
    }
    __syncthreads();
    val = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void fused_kernel(
    const float* x,
    float* out,
    int N, int C, int H, int W,
    int kernel_size,
    float eps,
    int groups,
    int num_blocks,
    int threads_per_block
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H * W) return;

    int n = idx / (C * H * W);
    int remainder = idx % (C * H * W);
    int c = remainder / (H * W);
    remainder %= (H * W);
    int h = remainder / W;
    int w = remainder % W;

    int group_idx = c / groups;
    int group_c = c % groups;

    float max_val = -INFINITY;
    for (int i = 0; i < kernel_size; ++i) {
        int input_h = h + i;
        if (input_h < 0 || input_h >= H) continue;
        float val = x[((n * C + group_c) * H + input_h) * W + w];
        max_val = fmaxf(max_val, val);
    }
    max_val = block_reduce_max(max_val);

    float sum_exp = 0.0f;
    for (int i = 0; i < kernel_size; ++i) {
        int input_h = h + i;
        if (input_h < 0 || input_h >= H) continue;
        float val = x[((n * C + group_c) * H + input_h) * W + w];
        sum_exp += expf((val - max_val) / 1.0f);
    }
    sum_exp = block_reduce_sum(sum_exp);

    float log_sum_exp = logf(sum_exp) + max_val;
    out[((n * C + group_c) * H + h) * W + w] = log_sum_exp;
}

torch::Tensor fused_cuda(
    torch::Tensor x,
    int kernel_size,
    float eps,
    int groups
) {
    int N = x.size(0);
    int C = x.size(1);
    int H = x.size(2);
    int W = x.size(3);
    int output_size = N * C * H * W;

    auto out = torch::empty_like(x);
    int num_blocks = (output_size + 255) / 256;
    fused_kernel<<<num_blocks, 256>>>(
        x.contiguous().data_ptr<float>(),
        out.data_ptr<float>(),
        N, C, H, W,
        kernel_size,
        eps,
        groups,
        num_blocks,
        256
    );
    return out;
}
"""

cpp_src = """
torch::Tensor fused_cuda(torch::Tensor x, int kernel_size, float eps, int groups);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_cuda'],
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
        x = self.conv(x)
        x = self.group_norm(x)
        x = self.tanh(x)
        x = self.hard_swish(x)
        x = x + self.conv(x)
        return fused_ops.fused_cuda(x, 3, self.group_norm.eps, self.group_norm.num_groups)