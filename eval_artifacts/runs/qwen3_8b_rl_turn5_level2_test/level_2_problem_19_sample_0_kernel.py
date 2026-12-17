import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for GELU and GroupNorm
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
    for (int mask = 16; mask > 0; mask >>= 1) {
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

__global__ void gelu_kernel(const float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float x = input[idx];
        float cdf = 0.5f * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
        output[idx] = x * cdf;
    }
}

__global__ void group_norm_kernel(const float* input, float* output, const float* gamma, const float* beta, 
                                  int N, int C, int H, int W, int group_size, int num_groups) {
    int n = blockIdx.x / num_groups;
    int g = blockIdx.x % num_groups;
    int c_start = g * group_size;
    int c_end = c_start + group_size;
    int h = blockIdx.y;
    int w = blockIdx.z;

    extern __shared__ float shared[];  // 1D array for shared memory

    int tid = threadIdx.x;
    int c = c_start + tid;

    if (n >= N || h >= H || w >= W || c >= C || c >= c_end) return;

    float sum = 0.0f;
    for (int i = 0; i < group_size; ++i) {
        int input_idx = n * C * H * W + c_start * H * W + h * W + w;
        input_idx += i * H * W;
        sum += input[input_idx];
    }

    sum = block_reduce_sum(sum) / group_size;

    float sum_sq = 0.0f;
    for (int i = 0; i < group_size; ++i) {
        int input_idx = n * C * H * W + c_start * H * W + h * W + w;
        input_idx += i * H * W;
        sum_sq += (input[input_idx] - sum) * (input[input_idx] - sum);
    }

    float inv_std = 1.0f / sqrtf(block_reduce_sum(sum_sq) / group_size + 1e-5f);

    for (int i = 0; i < group_size; ++i) {
        int input_idx = n * C * H * W + c_start * H * W + h * W + w;
        input_idx += i * H * W;
        float val = (input[input_idx] - sum) * inv_std;
        val = gamma[c] * val + beta[c];
        output[input_idx] = val;
    }
}

torch::Tensor gelu_cuda(torch::Tensor input) {
    int64_t size = input.numel();
    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    gelu_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), size);
    return output;
}

torch::Tensor group_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, int num_groups) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int num_blocks = N * num_groups;
    dim3 grid(num_blocks, H, W);

    int group_size = C / num_groups;
    size_t shared_size = group_size * sizeof(float);

    group_norm_kernel<<<grid, 256, shared_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        N, C, H, W,
        group_size,
        num_groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor gelu_cuda(torch::Tensor input);
torch::Tensor group_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, int num_groups);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gelu_cuda', 'group_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, groups, num_groups):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride)
        self.group_norm = nn.GroupNorm(num_groups=num_groups, num_channels=out_channels)

    def forward(self, x):
        x = torch.nn.functional.gelu(x)
        x = custom_ops.group_norm_cuda(x, self.group_norm.weight, self.group_norm.bias, self.group_norm.num_groups)
        return x