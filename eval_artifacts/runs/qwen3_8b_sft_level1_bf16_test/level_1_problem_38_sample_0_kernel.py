import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused L1 normalization
source = """
#include <torch/extension.h>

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

__global__ void l1_normalize_kernel(const float* input, float* output, int dim, int batch_size) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int num_elements = dim;
    float sum_abs = 0.0f;

    // Compute sum of absolute values
    for (int i = tid; i < num_elements; i += blockDim.x) {
        sum_abs += fabsf(input[row * dim + i]);
    }
    sum_abs = block_reduce_sum(sum_abs);

    // Compute mean and normalize
    if (tid == 0) {
        output[row * dim] = 1.0f / (sum_abs / num_elements);
    }
    __syncthreads();

    // Apply normalization
    const float inv_mean = output[row * dim];
    for (int i = tid; i < num_elements; i += blockDim.x) {
        output[row * dim + i] = input[row * dim + i] * inv_mean;
    }
}

torch::Tensor l1_normalize_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(dim == 1, "Only dim=1 supported");
    auto output = torch::empty_like(input);
    const int batch_size = input.size(0);
    const int num_elements = input.size(1);
    const int block_size = 256;
    const int grid_size = batch_size;
    
    l1_normalize_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements,
        batch_size
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor l1_normalize_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
l1_normalize = load_inline(
    name='l1_normalize',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['l1_normalize_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return l1_normalize.l1_normalize_cuda(x, 1)