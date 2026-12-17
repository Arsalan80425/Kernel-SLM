import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused sum reduction
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    static __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    v = warp_reduce_sum(v);

    if (lane == 0) {
        shared[wid] = v;
    }
    __syncthreads();

    v = (threadIdx.x < (blockDim.x + WARP_SIZE - 1) / WARP_SIZE) ? shared[lane] : 0.0f;
    if (wid == 0) {
        v = warp_reduce_sum(v);
    }
    return v;
}

__global__ void sum_reduce_kernel(const float* input, float* output, int num_elements, int stride, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    int64_t total_elements = input->size();
    int64_t stride_dim = input->stride(dim);
    int64_t stride_rest = input->numel() / total_elements;

    float sum = 0.0f;

    for (int64_t i = idx; i < total_elements; i += blockDim.x * gridDim.x) {
        int64_t offset = i * stride_rest;
        sum += input[offset];
    }

    sum = block_reduce_sum(sum);

    if (threadIdx.x == 0) {
        output[blockIdx.x] = sum;
    }
}

torch::Tensor sum_reduce_cuda(torch::Tensor input, int dim) {
    int64_t num_elements = input.numel() / input.size(dim);
    int64_t total_elements = input.numel();

    torch::Tensor output = torch::empty({num_elements}, input.options());

    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    sum_reduce_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        num_elements,
        input.stride(dim),
        dim
    );

    return output;
}
"""

cpp_src = """
torch::Tensor sum_reduce_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
sum_reduce = load_inline(
    name='sum_reduce',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['sum_reduce_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return sum_reduce.sum_reduce_cuda(x, self.dim)