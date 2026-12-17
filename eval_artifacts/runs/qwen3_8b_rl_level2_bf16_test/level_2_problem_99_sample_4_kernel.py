import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GELU + Softmax
source = """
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
    v = (lane_id < num_warps) ? shm[lane_id] : -INFINITY;
    v = warp_reduce_max(v);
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
    v = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    v = warp_reduce_sum(v);
    return v;
}

__global__ void gelu_softmax_kernel(const float* input, float* output, int row_size) {
    extern __shared__ float smem[];
    int row_idx = blockIdx.x;
    int tid = threadIdx.x;

    // Compute GELU for each element in row
    float val = input[row_idx * row_size + tid];
    float gelu = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));
    smem[tid] = gelu;
    __syncthreads();

    // Block-wide max reduction
    float max_val = block_reduce_max(smem[tid]);

    // Compute sum of exponentials
    float exp_val = expf(smem[tid] - max_val);
    float sum_exp = block_reduce_sum(exp_val);

    // Compute final softmax value
    output[row_idx * row_size + tid] = expf(smem[tid] - max_val - logf(sum_exp));
}

torch::Tensor gelu_softmax_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int row_size = input.size(1);
    int num_rows = input.size(0);
    const int block_size = 256;
    dim3 grid(num_rows);
    dim3 block(block_size);
    size_t shared_mem_size = block_size * sizeof(float);
    gelu_softmax_kernel<<<grid, block, shared_mem_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), row_size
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