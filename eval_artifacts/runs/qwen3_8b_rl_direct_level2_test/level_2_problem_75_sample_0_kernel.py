import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused GEMM, GroupNorm, Min, and Bias addition CUDA kernel
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_min(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        v = fminf(v, __shfl_xor_sync(0xffffffff, v, mask));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_min(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_min(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = (lane_id < num_warps) ? shm[lane_id] : INFINITY;
    v = warp_reduce_min(v);
    return v;
}

__global__ void fused_gemm_groupnorm_min_bias_kernel(
    const float* weight, const float* bias, const float* input,
    float* output, int M, int K, int N, int G, int C_per_group) {
    
    const int group_idx = blockIdx.x;
    const int c_start = group_idx * C_per_group;
    const int c_end = c_start + C_per_group;

    const float* group_weight = weight + c_start * N;
    const float* group_bias = bias + c_start * N;

    float min_val = INFINITY;
    for (int c = c_start; c < c_end; ++c) {
        const float* input_ptr = input + c * M;
        const float* weight_ptr = group_weight + c * K;
        float sum = 0.0f;
        for (int m = threadIdx.x; m < M; m += blockDim.x) {
            float val = input_ptr[m] * weight_ptr[m];
            sum += val * val;
        }
        sum = block_reduce_sum(sum);
        if (threadIdx.x == 0) {
            min_val = fminf(min_val, sum);
        }
    }

    if (threadIdx.x == 0) {
        min_val = block_reduce_min(min_val);
        output[group_idx] = min_val;
    }
}

torch::Tensor fused_gemm_groupnorm_min_bias_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int G, int C_per_group) {
    
    const int M = input.size(0);
    const int K = input.size(1);
    const int N = weight.size(0);
    const int C_total = weight.size(1);
    const int C_per_group = C_total / G;

    auto output = torch::empty({G}, input.options());

    const dim3 grid(G);
    const dim3 block(256);

    fused_gemm_groupnorm_min_bias_kernel<<<grid, block>>>(
        weight.data_ptr<float>(), bias.data_ptr<float>(), input.data_ptr<float>(),
        output.data_ptr<float>(), M, K, N, G, C_per_group);

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_groupnorm_min_bias_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int G, int C_per_group);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_groupnorm_min_bias_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, bias_shape):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.group_norm = nn.GroupNorm(num_groups, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return fused_ops.fused_gemm_groupnorm_min_bias_cuda(
            x, self.gemm.weight, self.bias, self.group_norm.num_groups, self.group_norm.num_channels // self.group_norm.num_groups
        )