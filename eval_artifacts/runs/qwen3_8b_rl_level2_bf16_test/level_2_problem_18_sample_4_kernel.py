import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for fused operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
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
    return warp_reduce_max(v);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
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
    return warp_reduce_sum(v);
}

__global__ void fused_ops_kernel(const float *input, float *output, int in_features, int out_features) {
    const int batch_idx = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = blockDim.x;

    // Linear layer computation
    const float *w = input + batch_idx * out_features * in_features;
    const float *b = w + in_features * out_features;
    float val = 0.0f;
    
    for (int i = tid; i < in_features; i += stride) {
        for (int j = 0; j < out_features; j++) {
            val += w[i * out_features + j] * input[batch_idx * in_features + i];
        }
        val += b[j];
    }

    // Shared memory for reductions
    __shared__ float sum_shm[256];
    __shared__ float max_shm[256];

    // Sum reduction
    float sum = block_reduce_sum(val);
    sum_shm[tid] = sum;
    __syncthreads();

    // Max reduction
    float max_val = -INFINITY;
    if (tid < in_features) {
        max_val = sum_shm[tid];
    }
    max_val = block_reduce_max(max_val);
    max_shm[tid] = max_val;
    __syncthreads();

    // Mean and logsumexp1
    float mean_val = max_shm[tid] / out_features;
    float logsumexp1 = mean_val + logf(out_features);
    max_val = block_reduce_max(logsumexp1);
    max_shm[tid] = max_val;
    __syncthreads();

    // Logsumexp2
    float logsumexp2 = max_shm[tid] + logf(1.0f);
    output[batch_idx] = logsumexp2;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, int in_features, int out_features) {
    const int batch_size = input.size(0);
    const int block_size = 256;
    const int grid_size = batch_size;
    
    auto output = torch::empty({batch_size, 1}, input.options());
    
    fused_ops_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        in_features,
        out_features
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, int in_features, int out_features);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        return fused_ops.fused_ops_cuda(x, self.linear.in_features, self.linear.out_features)