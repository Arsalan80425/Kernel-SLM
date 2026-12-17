import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused linear, scaling, clamping, logsumexp, and Mish
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, mask));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_max(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_max(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : -INFINITY;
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

__global__ void fused_ops_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float scale,
    float clamp_min,
    float clamp_max,
    int M,
    int K,
    int N,
    float* output
) {
    int batch_idx = blockIdx.x;
    int tid = threadIdx.x;

    if (batch_idx >= M) return;

    // Matrix multiplication with bias
    float sum = 0.0f;
    for (int k = tid; k < K; k += blockDim.x) {
        float val = input[batch_idx * K + k] * weight[k * N + tid];
        sum += val;
    }
    sum += bias[tid];

    // Apply scaling, clamping, and reduction
    sum = fmaxf(fminf(sum * scale, clamp_max), clamp_min);

    // Warp-level max reduction for logsumexp
    float max_val = warp_reduce_max(sum);
    __shared__ float s_max;
    if (tid == 0) {
        s_max = max_val;
    }
    __syncthreads();

    // Block-level sum reduction
    float sum_exp = 0.0f;
    for (int k = tid; k < K; k += blockDim.x) {
        sum_exp += expf((input[batch_idx * K + k] * weight[k * N + tid] + bias[tid]) * scale);
    }
    sum_exp += block_reduce_sum(sum_exp);

    // Compute final output
    output[batch_idx] = (logf(sum_exp / K) - s_max) * (tanhf(log1pf(expf(s_max))) * tanhf(log1pf(expf(s_max))) - 0.5f * tanhf(log1pf(expf(s_max))));
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float scale,
    float clamp_min,
    float clamp_max
) {
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, input.options());

    dim3 grid(M);
    dim3 block(256);

    fused_ops_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        scale,
        clamp_min,
        clamp_max,
        M,
        K,
        N,
        output.mutable_data_ptr<float>()
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float scale, float clamp_min, float clamp_max);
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
    def __init__(self, input_size, hidden_size, scale_factor, clamp_min, clamp_max):
        super().__init__()
        self.matmul = nn.Linear(input_size, hidden_size)
        self.scale_factor = scale_factor
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.matmul.weight,
            self.matmul.bias,
            self.scale_factor,
            self.clamp_min,
            self.clamp_max
        )