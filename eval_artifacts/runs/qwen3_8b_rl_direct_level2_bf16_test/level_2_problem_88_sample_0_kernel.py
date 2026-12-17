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
    const float* input, const float* weight, float* output,
    int M, int K, int N, int G, int C_per_group
) {
    extern __shared__ float sdata[];

    int group = blockIdx.x;
    int c = threadIdx.x;

    if (group >= G || c >= C_per_group) {
        return;
    }

    const float* input_group = input + group * C_per_group * K;
    const float* weight_group = weight + group * C_per_group;

    // Compute mean and variance
    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int i = 0; i < K; ++i) {
        float val = input_group[c * K + i];
        sum += val;
        sum_sq += val * val;
    }

    float mean = sum / K;
    float var = (sum_sq / K) - (mean * mean);

    // Normalize and apply first Swish
    for (int i = 0; i < K; ++i) {
        float val = (input_group[c * K + i] - mean) / sqrtf(var + 1e-5f);
        val = val * (1.0f + tanhf(val * 0.7978845608f));
        sdata[i] = val * weight_group[c];
    }

    __syncthreads();

    // Apply second Swish and write output
    for (int i = 0; i < K; ++i) {
        float val = sdata[i];
        val = val * (1.0f + tanhf(val * 0.7978845608f));
        output[group * C_per_group * N + c * N + i] = val;
    }
}

torch::Tensor gemm_groupnorm_swish_mul_swish_cuda(
    torch::Tensor input, torch::Tensor weight, int M, int K, int N, int G, int C_per_group
) {
    auto output = torch::empty({G, C_per_group, N}, input.options());
    int block_size = C_per_group;
    int grid_size = G;
    size_t shared_mem_size = K * sizeof(float);
    gemm_groupnorm_swish_mul_swish_kernel<<<grid_size, block_size, shared_mem_size>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), output.data_ptr<float>(),
        M, K, N, G, C_per_group
    );
    return output;
}
"""

cpp_src = """
torch::Tensor gemm_groupnorm_swish_mul_swish_cuda(torch::Tensor input, torch::Tensor weight, int M, int K, int N, int G, int C_per_group);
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
            x, self.multiply_weight, x.size(0), self.gemm.in_features, self.gemm.out_features,
            self.group_norm.num_groups, self.group_norm.num_channels_per_group
        )