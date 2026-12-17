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

__global__ void gemm_groupnorm_swish_mul_swish_kernel(
    const float* input,
    const float* weight,
    const float* gamma,
    const float* beta,
    float* output,
    int batch_size,
    int out_features,
    int num_groups,
    int group_size
) {
    const int n = blockIdx.x;
    const int c = blockIdx.y * blockDim.y + threadIdx.y;
    const int h = blockIdx.z * blockDim.z + threadIdx.z;

    if (n >= batch_size || c >= out_features || h >= group_size) return;

    const int group_idx = c / num_groups;
    const int group_offset = group_idx * num_groups * group_size;
    const int c_in_group = c % num_groups;
    const int h_in_group = h;

    const float* group_input = input + n * out_features * group_size + group_offset + c_in_group * group_size + h_in_group;
    float* group_output = output + n * out_features * group_size + group_offset + c_in_group * group_size + h_in_group;

    // Compute max and sum for group normalization
    float max_val = -INFINITY;
    float sum_val = 0.0f;
    for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
        max_val = fmaxf(max_val, group_input[i]);
        sum_val += group_input[i];
    }
    max_val = block_reduce_max(max_val);
    sum_val = block_reduce_sum(sum_val);

    const float mean = sum_val / group_size;
    const float var = block_reduce_sum((group_input[i] - mean) * (group_input[i] - mean)) / group_size;
    const float inv_std = rsqrtf(var + 1e-5f);

    // Apply group normalization
    for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
        group_input[i] = (group_input[i] - mean) * inv_std * gamma[c_in_group] + beta[c_in_group];
    }

    // Apply first Swish and multiply
    for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
        group_output[i] = group_input[i] * fminf(1.0f, group_input[i] * 0.5f + 0.5f);
    }

    // Apply second Swish and multiply with weight
    for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
        group_output[i] = group_output[i] * fminf(1.0f, group_output[i] * 0.5f + 0.5f) * weight[c_in_group];
    }
}

torch::Tensor gemm_groupnorm_swish_mul_swish_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor gamma,
    torch::Tensor beta,
    int num_groups,
    int group_size
) {
    const int batch_size = input.size(0);
    const int out_features = input.size(1);
    const int spatial_size = input.size(2);

    auto output = torch::empty_like(input);

    const dim3 block(256);
    const dim3 grid(
        batch_size,
        out_features / num_groups + 1,
        spatial_size / group_size + 1
    );

    gemm_groupnorm_swish_mul_swish_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        gamma.const_data_ptr<float>(),
        beta.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        out_features,
        num_groups,
        group_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor gemm_groupnorm_swish_mul_swish_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor gamma,
    torch::Tensor beta,
    int num_groups,
    int group_size
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gemm_groupnorm_swish_mul_swish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, multiply_weight_shape):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.group_norm = nn.GroupNorm(num_groups, out_features)
        self.multiply_weight = nn.Parameter(torch.randn(multiply_weight_shape))

    def forward(self, x):
        return fused_ops.gemm_groupnorm_swish_mul_swish_cuda(
            x,
            self.multiply_weight,
            self.group_norm.weight,
            self.group_norm.bias,
            self.group_norm.num_groups,
            self.group_norm.num_channels // self.group_norm.num_groups
        )