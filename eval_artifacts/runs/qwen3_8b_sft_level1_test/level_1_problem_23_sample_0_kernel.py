import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused softmax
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

__global__ void fused_softmax_kernel(const float* input, float* output, int D) {
    const int row = blockIdx.x;
    const float* row_input = input + row * D;
    float* row_output = output + row * D;

    // Compute max
    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        max_val = fmaxf(max_val, row_input[i]);
    }
    max_val = block_reduce_max(max_val);

    // Compute sum of exp(x - max)
    float sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        sum += expf(row_input[i] - max_val);
    }
    sum = block_reduce_sum(sum);

    // Compute final result
    const float inv_sum = 1.0f / sum;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        row_output[i] = expf(row_input[i] - max_val) * inv_sum;
    }
}

torch::Tensor fused_softmax_cuda(torch::Tensor input) {
    TORCH_CHECK(input.dim() >= 2, "Input must have at least 2 dimensions");
    const int batch_size = input.size(0);
    const int D = input.size(1);
    auto output = torch::empty_like(input);
    
    const int block_size = 256;
    const int grid_size = batch_size;
    
    fused_softmax_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        D
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_softmax_cuda(torch::Tensor input);
"""

# Compile and load CUDA extension
fused_softmax = load_inline(
    name='fused_softmax',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_softmax.fused_softmax_cuda(x)