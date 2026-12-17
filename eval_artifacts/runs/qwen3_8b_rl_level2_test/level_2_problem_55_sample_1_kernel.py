import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for linear, max pooling, and sum reduction
source = """
#include <torch/extension.h>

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

__global__ void fused_linear_max_pool_sum_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int in_features,
    int out_features,
    int kernel_size
) {
    const int batch_idx = blockIdx.x;
    const int tid = threadIdx.x;
    const int num_warps = blockDim.x / WARP_SIZE;

    // Compute dot product with bias
    float dot = 0.0f;
    for (int i = tid; i < in_features; i += blockDim.x) {
        dot += input[batch_idx * in_features + i] * weight[i * out_features + tid];
    }
    dot += bias[tid];

    // Max pooling reduction
    float max_val = -INFINITY;
    for (int i = tid; i < in_features; i += blockDim.x) {
        max_val = fmaxf(max_val, dot + (i / kernel_size));
    }
    max_val = block_reduce_max(max_val);

    // Sum reduction
    float sum = max_val;
    for (int i = tid; i < in_features; i += blockDim.x) {
        sum += max_val;
    }
    sum = block_reduce_sum(sum);

    // Write final result
    if (tid == 0) {
        output[batch_idx * out_features + blockIdx.x] = sum;
    }
}

torch::Tensor fused_linear_max_pool_sum_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size
) {
    const int batch_size = input.size(0);
    const int in_features = input.size(1);
    const int out_features = weight.size(0);
    const int block_size = 256;
    const int grid_size = batch_size;

    auto output = torch::empty({batch_size, out_features}, input.options());

    fused_linear_max_pool_sum_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        in_features,
        out_features,
        kernel_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_linear_max_pool_sum_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_linear_max_pool_sum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, kernel_size, scale_factor):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.max_pool = nn.MaxPool1d(kernel_size)
        self.scale_factor = scale_factor

    def forward(self, x):
        return fused_ops.fused_linear_max_pool_sum_cuda(
            x,
            self.matmul.weight,
            self.matmul.bias,
            self.max_pool.kernel_size[0]
        ) * self.scale_factor