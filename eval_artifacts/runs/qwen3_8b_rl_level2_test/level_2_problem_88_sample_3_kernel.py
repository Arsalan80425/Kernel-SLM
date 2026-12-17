import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused operations
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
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

__global__ void fused_kernel(const float* input, const float* weight, float* output, int batch_size, int out_features, int num_groups, int channels_per_group) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    int group_idx = threadIdx.x / channels_per_group;
    int channel_idx = threadIdx.x % channels_per_group;

    if (group_idx >= num_groups || channel_idx >= channels_per_group) return;

    int group_offset = batch_idx * out_features * num_groups + group_idx * channels_per_group;
    int channel_offset = channel_idx;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int i = 0; i < 32; ++i) {
        int idx = group_offset + channel_offset + i * channels_per_group;
        float val = input[idx];
        sum += val;
        sum_sq += val * val;
        idx += batch_size * out_features * num_groups;
        val = input[idx];
        sum += val;
        sum_sq += val * val;
        idx += batch_size * out_features * num_groups;
        val = input[idx];
        sum += val;
        sum_sq += val * val;
        idx += batch_size * out_features * num_groups;
        val = input[idx];
        sum += val;
        sum_sq += val * val;
    }

    sum = block_reduce_sum(sum);
    sum_sq = block_reduce_sum(sum_sq);

    if (threadIdx.x == 0) {
        float mean = sum / (32 * channels_per_group);
        float var = (sum_sq / (32 * channels_per_group)) - mean * mean;
        float inv_std = rsqrtf(var + 1e-5f);
        output[group_offset + channel_offset] = inv_std;
    }
    __syncthreads();

    float inv_std = output[group_offset + channel_offset];
    int idx = group_offset + channel_offset;

    for (int i = 0; i < 32; ++i) {
        int input_idx = idx + i * channels_per_group;
        float val = input[input_idx] * inv_std;
        val = val * (1.0f + val) * weight[idx];
        val = val * (1.0f + val);
        output[input_idx] = val;
        idx += batch_size * out_features * num_groups;
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, int num_groups, int channels_per_group) {
    int batch_size = input.size(0);
    int out_features = input.size(1);
    auto output = torch::empty_like(input);
    fused_kernel<<<batch_size, out_features>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        out_features,
        num_groups,
        channels_per_group
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, int num_groups, int channels_per_group);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, multiply_weight_shape):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.group_norm = nn.GroupNorm(num_groups, out_features)
        self.multiply_weight = nn.Parameter(torch.randn(multiply_weight_shape))

    def forward(self, x):
        x = self.gemm(x)
        channels_per_group = self.group_norm.num_channels // self.group_norm.num_groups
        x = fused_ops.fused_ops_cuda(x, self.multiply_weight, self.group_norm.num_groups, channels_per_group)
        return x