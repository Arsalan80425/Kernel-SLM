import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused Frobenius norm normalization
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    const int num_warps = blockDim.x / WARP_SIZE;
    val = warp_reduce_sum(val);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = val;
    }
    __syncthreads();
    val = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void fused_norm_kernel(const float* input, float* output, int num_elements) {
    extern __shared__ float sdata[];
    float sum = 0.0f;
    
    // First pass: compute sum of squares
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_elements; i += gridDim.x * blockDim.x) {
        sum += input[i] * input[i];
    }
    
    // Block reduction for sum
    sum = block_reduce_sum(sum);
    if (threadIdx.x == 0) {
        sdata[0] = sum;
    }
    __syncthreads();
    
    // Second pass: normalize elements
    if (threadIdx.x == 0) {
        float total_sum = sdata[0];
        float norm = sqrtf(total_sum);
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_elements; i += gridDim.x * blockDim.x) {
            output[i] = input[i] / norm;
        }
    }
}

torch::Tensor fused_norm_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_norm_kernel<<<grid_size, block_size, sizeof(float)>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor fused_norm_cuda(torch::Tensor input);
"""

# Load the CUDA extension
fused_norm = load_inline(
    name='fused_norm',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_norm.fused_norm_cuda(x)