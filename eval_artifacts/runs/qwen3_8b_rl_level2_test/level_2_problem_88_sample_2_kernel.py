import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused GEMM, GroupNorm, Swish, and Multiply operations
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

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

__global__ void gemm_groupnorm_swish_mul_swish_kernel(
    const float* weight, const float* bias, const float* multiply_weight,
    const float* input, float* output, int M, int K, int N, int group_size
) {
    extern __shared__ float sdata[];
    int num_warps = blockDim.x / WARP_SIZE;

    // Compute row/column index
    int row = blockIdx.x;
    int c = row % N;
    int g = row / N;

    // Load input elements for group
    int tid = threadIdx.x;
    int input_idx = g * K + tid;
    if (input_idx < K) {
        sdata[tid] = input[input_idx];
    } else {
        sdata[tid] = 0.0f;
    }
    __syncthreads();

    // Compute max and sum
    float max_val = -INFINITY;
    for (int i = tid; i < K; i += blockDim.x) {
        max_val = fmaxf(max_val, sdata[i]);
    }
    max_val = block_reduce_max(max_val);

    float sum = 0.0f;
    for (int i = tid; i < K; i += blockDim.x) {
        sum += sdata[i];
    }
    sum = block_reduce_sum(sum);
    float mean = sum / K;
    float var = block_reduce_sum((sdata[tid] - mean) * (sdata[tid] - mean)) / K;

    float inv_std = rsqrtf(var + 1e-5f);

    // Compute output elements
    for (int i = tid; i < N; i += num_warps * WARP_SIZE) {
        int idx = g * N * K + i * K + c;
        float x = (sdata[i * K + c] - mean) * inv_std * weight[c] + bias[c];
        float s1 = x * sigmoidf(x);
        float s2 = s1 * multiply_weight[c];
        output[idx] = s2 * sigmoidf(s2);
    }
}

torch::Tensor gemm_groupnorm_swish_mul_swish_cuda(
    torch::Tensor weight, torch::Tensor bias, torch::Tensor multiply_weight,
    torch::Tensor input, int M, int K, int N, int group_size
) {
    int total_rows = M * N;
    int block_size = 256;
    int num_warps = block_size / WARP_SIZE;

    auto output = torch::empty({M, N}, input.options());
    dim3 grid(total_rows);
    dim3 block(block_size);
    size_t shared_mem = num_warps * sizeof(float);
    gemm_groupnorm_swish_mul_swish_kernel<<<grid, block, shared_mem>>>(
        weight.data_ptr<float>(), bias.data_ptr<float>(),
        multiply_weight.data_ptr<float>(), input.data_ptr<float>(),
        output.data_ptr<float>(), M, K, N, group_size
    );
    return output;
}
"""

cpp_src = """
torch::Tensor gemm_groupnorm_swish_mul_swish_cuda(
    torch::Tensor weight, torch::Tensor bias, torch::Tensor multiply_weight,
    torch::Tensor input, int M, int K, int N, int group_size
);
"""

# Load CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gemm_groupnorm_swish_mul_swish_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, multiply_weight_shape):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.group_norm = nn.GroupNorm(num_groups, out_features)
        self.multiply_weight = nn.Parameter(torch.randn(multiply_weight_shape))

    def forward(self, x):
        M = x.size(0)
        K = x.size(1)
        N = self.gemm.out_features
        group_size = self.group_norm.num_groups

        # Fused GEMM+GroupNorm+Swish+Mul+Swish
        output = fused_ops.gemm_groupnorm_swish_mul_swish_cuda(
            self.gemm.weight, self.gemm.bias,
            self.multiply_weight, x, M, K, N, group_size
        )
        return output