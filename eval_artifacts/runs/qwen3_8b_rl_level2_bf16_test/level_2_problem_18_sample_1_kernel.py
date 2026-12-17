import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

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

__global__ void fused_kernel(const float* weight, const float* bias, const float* x, float* out, int batch_size, int in_features, int out_features) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = tid / out_features;
    const int f = tid % out_features;

    if (b >= batch_size || f >= out_features) return;

    const float* x_row = x + b * in_features;
    float sum = 0.0f;

    // Matrix multiplication
    for (int i = threadIdx.x; i < in_features; i += blockDim.x) {
        sum += x_row[i] * weight[i * out_features + f];
    }

    // Add bias
    sum += bias[f];

    // Max reduction
    const float max_val = block_reduce_max(sum);

    // Sum reduction
    const float sum_val = block_reduce_sum(max_val);

    // LogSumExp
    const float log_sum_exp = logf(sum_val) + max_val;

    // Write output
    out[b * out_features + f] = log_sum_exp;
}

torch::Tensor fused_ops_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    const int batch_size = x.size(0);
    const int in_features = x.size(1);
    const int out_features = weight.size(0);

    torch::Tensor out = torch::empty({batch_size, out_features}, x.options());

    const int block_size = 256;
    const int grid_size = (batch_size * out_features + block_size - 1) / block_size;

    fused_kernel<<<grid_size, block_size>>>(
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        x.data_ptr<float>(),
        out.data_ptr<float>(),
        batch_size,
        in_features,
        out_features
    );

    return out;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);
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
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        return fused_ops.fused_ops_cuda(x, self.linear.weight, self.linear.bias)