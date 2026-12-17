import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused sum reduction
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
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

__global__ void sum_reduce_kernel(const float* input, float* output, int dim_size, int dim_idx) {
    int batch_idx = blockIdx.x;
    int output_idx = batch_idx * dim_size;
    output[output_idx] = 0.0f;

    int stride = 1;
    for (int i = dim_idx; i < input.dim(); ++i) {
        stride *= input.size(i);
    }

    const float* input_ptr = input.data_ptr<float>() + batch_idx * stride;
    float* shared = shared_mem;

    int tid = threadIdx.x;
    int num_elements = dim_size;
    int block_size = blockDim.x;

    for (int i = tid; i < num_elements; i += block_size) {
        shared[i] = input_ptr[i];
    }
    __syncthreads();

    for (int s = block_size/2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[output_idx] = shared[0];
    }
}

torch::Tensor sum_reduce_cuda(torch::Tensor input, int dim) {
    int dim_size = input.size(dim);
    int total_output_elements = input.numel() / dim_size;
    torch::Tensor output = torch::empty({total_output_elements, dim_size}, input.options());

    dim3 grid(total_output_elements);
    dim3 block(256);
    size_t shared_mem = 256 * sizeof(float);
    sum_reduce_kernel<<<grid, block, shared_mem>>>(input.data_ptr<float>(), output.data_ptr<float>(), dim_size, dim);

    return output;
}
"""

cpp_src = """
torch::Tensor sum_reduce_cuda(torch::Tensor input, int dim);
"""

# Compile and load the CUDA extension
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