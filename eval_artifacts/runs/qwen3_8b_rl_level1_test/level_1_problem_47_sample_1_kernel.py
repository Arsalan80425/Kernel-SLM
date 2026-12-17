import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for sum reduction
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask /= 2) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    __shared__ float shared[32];
    int warp_id = threadIdx.x / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;
    
    val = warp_reduce_sum(val);
    
    if (lane_id == 0) {
        shared[warp_id] = val;
    }
    __syncthreads();
    
    val = (threadIdx.x < (blockDim.x / WARP_SIZE)) ? shared[lane_id] : 0.0f;
    val = warp_reduce_sum(val);
    
    return val;
}

__global__ void sum_reduce_kernel(const float* input, float* output, int N, int D, int reduce_dim) {
    int block_idx = blockIdx.x;
    int tid = threadIdx.x;
    int num_warps = blockDim.x / WARP_SIZE;

    float sum = 0.0f;

    // Calculate input indices
    int64_t stride = 1;
    for (int i = reduce_dim + 1; i < N; ++i) {
        stride *= input->size(i);
    }

    for (int i = tid; i < D; i += blockDim.x) {
        int64_t idx = block_idx * stride + i;
        sum += input[idx];
    }

    sum = block_reduce_sum(sum);

    if (tid == 0) {
        output[block_idx] = sum;
    }
}

torch::Tensor sum_reduce_cuda(torch::Tensor input, int dim) {
    auto sizes = input.sizes().vec();
    int64_t reduce_size = input.size(dim);
    std::vector<int64_t> output_sizes = sizes;
    output_sizes[dim] = 1;
    
    // Calculate stride for reduction dimension
    int64_t stride = 1;
    for (int i = dim + 1; i < sizes.size(); ++i) {
        stride *= input.size(i);
    }

    auto output = torch::empty(output_sizes, input.options());
    int num_elements = input.numel() / reduce_size;

    const int block_size = 256;
    dim3 grid(num_elements);
    dim3 block(block_size);

    sum_reduce_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input.numel(),
        reduce_size,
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