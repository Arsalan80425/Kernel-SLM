import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear, logsumexp, leaky_relu, and gelu operations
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

__global__ void fused_kernel(
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    const float* __restrict__ x,
    float* __restrict__ output,
    int M,
    int K,
    int N,
    float negative_slope,
    float gelu_scale,
    float gelu_shift
) {
    extern __shared__ float sdata[];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    float max_val = -INFINITY;
    float sum = 0.0f;

    for (int k = tid; k < K; k += blockDim.x) {
        const float val = x[row * K + k];
        max_val = fmaxf(max_val, val);
        sum += val;
    }

    max_val = block_reduce_max(max_val);
    sum = block_reduce_sum(sum);

    const float log_sum_exp = logf(sum) - logf(K);

    const float leaky_relu = fmaxf(log_sum_exp, negative_slope * log_sum_exp);

    const float gelu = 0.5f * leaky_relu * (1.0f + tanhf(gelu_scale * (leaky_relu + gelu_shift)));

    output[row] = gelu;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    float negative_slope,
    float gelu_scale,
    float gelu_shift
) {
    const int M = x.size(0);
    const int K = x.size(1);
    const int N = weight.size(0);

    auto output = torch::empty({M, N}, x.options());

    const dim3 grid(M);
    const dim3 block(256);
    const size_t shared_mem = 256 * sizeof(float);

    fused_kernel<<<grid, block, shared_mem>>>(
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        x.data_ptr<float>(),
        output.data_ptr<float>(),
        M,
        K,
        N,
        negative_slope,
        gelu_scale,
        gelu_shift
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, float negative_slope, float gelu_scale, float gelu_shift);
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
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.linear.weight,
            self.linear.bias,
            0.01,
            0.0f,
            0.0f
        )