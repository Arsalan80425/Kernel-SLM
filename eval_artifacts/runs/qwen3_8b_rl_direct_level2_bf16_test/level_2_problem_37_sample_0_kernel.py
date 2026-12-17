import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused kernel for matmul, Swish, bias add, and GroupNorm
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
    v = (lane_id < num_warps) ? shm[lane_id] : -INFINITY;
    v = warp_reduce_max(v);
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
    v = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    v = warp_reduce_sum(v);
    return v;
}

__global__ void fused_kernel(
    const float* matmul_weights, const float* matmul_bias,
    const float* input, float* output,
    const float* bias, const float* gamma, const float* beta,
    int M, int K, int N, int num_groups, int group_size
) {
    extern __shared__ float sdata[];

    const int group_idx = blockIdx.x;
    const int group_start = group_idx * group_size;
    const int group_end = group_start + group_size;

    const float* group_weights = matmul_weights + group_start * K;
    const float* group_bias = matmul_bias + group_start * N;

    // Load weights and bias into shared memory
    for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
        sdata[i * K] = group_weights[i * K];
        sdata[i * K + K] = group_bias[i];
    }
    __syncthreads();

    // Compute matmul and add bias
    float sum = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        float val = 0.0f;
        for (int i = 0; i < group_size; i++) {
            val += sdata[i * K + k] * input[i * K];
        }
        val += sdata[group_size * K + i];
        sum += val;
    }

    // Apply Swish and add bias
    const float max_val = block_reduce_max(sum);
    const float sum_normalized = sum / max_val;
    const float swish = sum_normalized * (1.0f + tanhf(sum_normalized * 0.7978845608f));
    const float final_val = swish + bias[group_idx];

    // Compute group norm
    const float* group_gamma = gamma + group_start;
    const float* group_beta = beta + group_start;
    const float inv_std = 1.0f / sqrtf(block_reduce_sum((final_val - sum_normalized) * (final_val - sum_normalized)) / group_size + 1e-5f);

    // Write output
    const int output_idx = blockIdx.x * N + threadIdx.x;
    if (output_idx < M * N) {
        output[output_idx] = (final_val - sum_normalized) * inv_std * group_gamma[group_idx] + group_beta[group_idx];
    }
}

torch::Tensor fused_op(
    torch::Tensor matmul_weights, torch::Tensor matmul_bias,
    torch::Tensor input, torch::Tensor bias,
    torch::Tensor gamma, torch::Tensor beta,
    int num_groups, int group_size
) {
    const int M = input.size(0);
    const int K = matmul_weights.size(1);
    const int N = matmul_weights.size(0);
    const int block_size = 256;
    const int grid_size = num_groups;

    auto output = torch::empty({M, N}, input.options());

    fused_kernel<<<grid_size, block_size, block_size * K * sizeof(float)>>>(
        matmul_weights.data_ptr<float>(),
        matmul_bias.data_ptr<float>(),
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        bias.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        M, K, N, num_groups, group_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_op(
    torch::Tensor matmul_weights, torch::Tensor matmul_bias,
    torch::Tensor input, torch::Tensor bias,
    torch::Tensor gamma, torch::Tensor beta,
    int num_groups, int group_size
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_op'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, bias_shape):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.group_norm = nn.GroupNorm(num_groups, out_features)

    def forward(self, x):
        return fused_ops.fused_op(
            self.matmul.weight, self.matmul.bias,
            x, self.bias,
            self.group_norm.weight, self.group_norm.bias,
            self.group_norm.num_groups, self.group_norm.num_channels
        )