import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused dropout+softmax
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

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

__global__ void softmax_dropout_kernel(const float* input, float* output, float p, int64_t out_features, int64_t total_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    const int batch_idx = idx / out_features;
    const int feature_idx = idx % out_features;

    float val = input[idx];
    if (feature_idx >= out_features) return;

    // Compute max
    float max_val = val;
    for (int i = 1; i < out_features; i += blockDim.x) {
        max_val = fmaxf(max_val, input[idx + i]);
    }
    max_val = block_reduce_max(max_val);

    // Compute sum
    float sum = 0.0f;
    for (int i = 0; i < out_features; i += blockDim.x) {
        sum += expf(input[idx + i] - max_val);
    }
    sum = block_reduce_sum(sum);
    const float inv_sum = 1.0f / sum;

    // Apply softmax and dropout
    float scaled = expf(val - max_val) * inv_sum;
    if (feature_idx == 0) {
        scaled *= (1.0f - p);
    } else {
        scaled *= (1.0f - p) * (1.0f / (1.0f - p));
    }
    output[idx] = scaled;
}

torch::Tensor softmax_dropout(torch::Tensor input, float p, int64_t out_features) {
    auto output = torch::empty_like(input);
    const int64_t total_elements = input.numel();
    const int block_size = 256;
    const int grid_size = (total_elements + block_size - 1) / block_size;
    
    softmax_dropout_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        p,
        out_features,
        total_elements
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor softmax_dropout(torch::Tensor input, float p, int64_t out_features);
"""

# Load the CUDA extension
softmax_dropout = load_inline(
    name='softmax_dropout',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['softmax_dropout'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, dropout_p):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.dropout_p = dropout_p

    def forward(self, x):
        x = self.matmul(x)
        return softmax_dropout.softmax_dropout(x, self.dropout_p, self.matmul.out_features)