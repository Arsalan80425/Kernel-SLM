import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GroupNorm + LeakyReLU + Scale
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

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

__global__ void gn_leaky_sum_kernel(
    const float *input,
    float *output,
    const float *gamma,
    const float *beta,
    float eps,
    int num_groups,
    int group_size,
    int num_channels,
    int num_elements,
    float negative_slope
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    const int C = num_channels;
    const int G = num_groups;
    const int S = group_size;

    const int group_id = idx / S;
    const int channel_id = (idx % S) / C;
    const int s_idx = idx % C;

    const int c_in_group = C / G;

    float sum_x = 0.0f;
    float sum_sq_x = 0.0f;

    for (int i = 0; i < S; ++i) {
        const int input_idx = group_id * S + i * C + s_idx;
        const float x = input[input_idx];
        sum_x += x;
        sum_sq_x += x * x;
    }

    const float mean = sum_x / S;
    const float var = (sum_sq_x / S) - (mean * mean);
    const float inv_std = rsqrtf(var + eps);

    const float gamma_val = gamma[channel_id];
    const float beta_val = beta[channel_id];

    const float inv_std_scaled = gamma_val * inv_std;

    const float x_norm = (inv_std_scaled * (input[idx] - mean)) + beta_val;
    const float leaky_relu = x_norm > 0 ? x_norm : x_norm * negative_slope;
    output[idx] = leaky_relu * 2.0f;
}

torch::Tensor gn_leaky_sum_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    float eps,
    int num_groups,
    int num_channels,
    int group_size
) {
    const int num_elements = input.numel();
    torch::Tensor output = torch::empty_like(input);

    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;

    gn_leaky_sum_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        gamma.const_data_ptr<float>(),
        beta.const_data_ptr<float>(),
        eps,
        num_groups,
        group_size,
        num_channels,
        num_elements,
        0.01f
    );

    return output;
}
"""

cpp_src = """
torch::Tensor gn_leaky_sum_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, float eps, int num_groups, int num_channels, int group_size);
"""

# Compile and load the CUDA extension
gn_extension = load_inline(
    name='gn_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gn_leaky_sum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_groups, eps=1e-5, negative_slope=0.01):
        super().__init__()
        self.fc = nn.Linear(input_size, hidden_size)
        self.gn = nn.GroupNorm(num_groups=num_groups, num_channels=hidden_size, eps=eps)
        self.leaky_relu = nn.LeakyReLU(negative_slope=negative_slope)

    def forward(self, x):
        x = self.fc(x)
        gamma = self.gn.weight
        beta = self.gn.bias
        eps = self.gn.eps
        num_groups = self.gn.num_groups
        num_channels = self.gn.num_channels
        group_size = self.gn.num_channels // self.gn.num_groups
        return gn_extension.gn_leaky_sum_cuda(x, gamma, beta, eps, num_groups, num_channels, group_size)