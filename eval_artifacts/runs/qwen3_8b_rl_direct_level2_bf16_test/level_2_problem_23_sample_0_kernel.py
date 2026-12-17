import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused Conv3d + GroupNorm + Mean
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cublasLt.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_sum(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void group_norm_kernel(const float* input, float* output, int N, int C, int D, int H, int W, int G, float eps) {
    int n = blockIdx.x;
    int g = blockIdx.y;
    int c = blockIdx.z;

    if (n >= N || g >= G || c >= C) return;

    int start_c = g * C / G;
    int end_c = (g + 1) * C / G;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < end_c - start_c; i += blockDim.x) {
        int idx = n * C * D * H * W + (start_c + i) * D * H * W + threadIdx.y * H * W + threadIdx.z * W;
        float val = input[idx];
        sum_sq += val * val;
    }

    sum_sq = block_reduce_sum(sum_sq);

    float inv_std = rsqrtf(sum_sq + eps);
    float mean = sum_sq * inv_std;

    for (int i = threadIdx.x; i < end_c - start_c; i += blockDim.x) {
        int idx = n * C * D * H * W + (start_c + i) * D * H * W + threadIdx.y * H * W + threadIdx.z * W;
        output[idx] = (input[idx] - mean) * inv_std;
    }
}

__global__ void mean_kernel(const float* input, float* output, int N, int C, int D, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float sum = 0.0f;
    for (int i = threadIdx.y; i < C; i += blockDim.y) {
        for (int j = threadIdx.z; j < D * H * W; j += blockDim.z) {
            int c = i;
            int dhw = j / (H * W);
            int hw = j % (H * W);
            int h = hw / W;
            int w = hw % W;
            int input_idx = idx * C * D * H * W + c * D * H * W + dhw * H * W + h * W + w;
            sum += input[idx * C * D * H * W + c * D * H * W + dhw * H * W + h * W + w];
        }
    }

    sum = block_reduce_sum(sum);

    if (threadIdx.y == 0 && threadIdx.z == 0) {
        output[idx] = sum / (C * D * H * W);
    }
}

torch::Tensor group_norm_cuda(torch::Tensor input, int num_groups, float eps) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);
    int G = num_groups;

    auto output = torch::empty_like(input);
    dim3 grid(N, G, C);
    dim3 block(256, 16, 16);
    group_norm_kernel<<<grid, block>>>(input.data_ptr<float>(), output.data_ptr<float>(), N, C, D, H, W, G, eps);
    return output;
}

torch::Tensor mean_cuda(torch::Tensor input) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    auto output = torch::empty(N, input.options());
    int block_size = 256;
    int grid_size = (N + block_size - 1) / block_size;
    mean_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), N, C, D, H, W);
    return output;
}
"""

cpp_src = """
torch::Tensor group_norm_cuda(torch::Tensor input, int num_groups, float eps);
torch::Tensor mean_cuda(torch::Tensor input);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['group_norm_cuda', 'mean_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.group_norm = nn.GroupNorm(num_groups, out_channels)

    def forward(self, x):
        x = self.conv(x)
        x = fused_ops.group_norm_cuda(x, self.group_norm.num_groups, self.group_norm.eps)
        x = fused_ops.mean_cuda(x)
        return x