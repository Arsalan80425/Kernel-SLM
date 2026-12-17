import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused mean reduction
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

__global__ void mean_kernel(const float* input, float* output, int dim_size, int total_elements) {
    int block_idx = blockIdx.x;
    int batch_idx = block_idx / dim_size;
    int remaining_idx = block_idx % dim_size;

    if (batch_idx >= total_elements) return;

    float sum = 0.0f;

    for (int i = threadIdx.x; i < dim_size; i += blockDim.x) {
        int idx = batch_idx * dim_size + remaining_idx * dim_size + i;
        sum += input[idx];
    }

    sum = block_reduce_sum(sum);

    if (threadIdx.x == 0) {
        output[batch_idx] = sum / dim_size;
    }
}

torch::Tensor mean_cuda(torch::Tensor input, int dim) {
    auto sizes = input.sizes();
    int64_t dim_size = sizes[dim];
    int64_t total_elements = input.numel() / dim_size;

    auto output = torch::empty({total_elements}, input.options());

    int block_size = 256;
    int grid_size = total_elements;

    mean_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        dim_size,
        total_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor mean_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
fused_mean = load_inline(
    name='fused_mean',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['mean_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_mean.mean_cuda(x, self.dim)