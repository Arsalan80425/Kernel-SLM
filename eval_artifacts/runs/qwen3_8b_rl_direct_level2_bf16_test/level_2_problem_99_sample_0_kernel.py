import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused GELU + Softmax CUDA kernel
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

__global__ void gelu_softmax_kernel(const float* input, float* output, int M, int K) {
    extern __shared__ float smem[];
    int row = blockIdx.x;
    if (row >= M) return;

    float* col_smem = smem + threadIdx.x * K;
    float* max_smem = smem + K * blockDim.x;

    // Load input column
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        col_smem[i] = input[row * K + i];
    }
    __syncthreads();

    // Compute max
    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        max_val = fmaxf(max_val, col_smem[i]);
    }
    max_smem[threadIdx.x] = max_val;
    __syncthreads();

    max_val = block_reduce_max(max_smem[0]);

    // Compute sum of exp(col_smem - max_val)
    float sum = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        sum += expf(col_smem[i] - max_val);
    }
    sum = block_reduce_sum(sum);

    // Compute output
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        float x = col_smem[i] - max_val;
        float gelu = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
        output[row * K + i] = expf(x) * gelu / sum;
    }
}

torch::Tensor gelu_softmax_cuda(torch::Tensor input) {
    int M = input.size(0);
    int K = input.size(1);
    auto output = torch::empty_like(input);
    const int block_size = 256;
    dim3 grid(M);
    dim3 block(block_size);
    size_t shared_mem = K * block_size + K;
    gelu_softmax_kernel<<<grid, block, shared_mem>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        M,
        K
    );
    return output;
}
"""

cpp_src = """
torch::Tensor gelu_softmax_cuda(torch::Tensor input);
"""

# Load the CUDA extension
gelu_softmax = load_inline(
    name='gelu_softmax',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gelu_softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = self.linear(x)
        return gelu_softmax.gelu_softmax_cuda(x)