import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused max reduction and log_softmax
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

__global__ void log_softmax_kernel(const float* input, float* output, int num_elements) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    float max_val = -INFINITY;
    for (int i = tid; i < num_elements; i += blockDim.x) {
        max_val = fmaxf(max_val, input[row * num_elements + i]);
    }
    max_val = block_reduce_max(max_val);

    float sum_exp = 0.0f;
    for (int i = tid; i < num_elements; i += blockDim.x) {
        sum_exp += expf(input[row * num_elements + i] - max_val);
    }
    sum_exp = block_reduce_sum(sum_exp);
    const float log_sum = logf(sum_exp);

    for (int i = tid; i < num_elements; i += blockDim.x) {
        output[row * num_elements + i] = input[row * num_elements + i] - max_val - log_sum;
    }
}

torch::Tensor log_softmax_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(dim == 1, "Only dim=1 supported");
    const int num_rows = input.size(0);
    const int num_elements = input.numel() / num_rows;
    
    torch::Tensor output = torch::empty_like(input);
    
    const int block_size = 256;
    const dim3 grid(num_rows);
    const dim3 block(block_size);
    
    log_softmax_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        num_elements
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor log_softmax_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
log_softmax_extension = load_inline(
    name='log_softmax_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['log_softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int = 1):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return log_softmax_extension.log_softmax_cuda(x, self.dim)