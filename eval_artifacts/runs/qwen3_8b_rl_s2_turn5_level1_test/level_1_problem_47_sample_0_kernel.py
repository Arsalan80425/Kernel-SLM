import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for sum reduction along a specified dimension
source = """
#include <torch/extension.h>

__global__ void sum_reduce_kernel(const float* input, float* output, int num_elements, int dim_size) {
    int tid = threadIdx.x;
    int block_size = blockDim.x;
    int grid_size = blockIdx.x;

    // Each thread processes elements in a chunk
    int start_idx = tid * dim_size;
    float local_sum = 0.0f;

    for (int i = start_idx; i < num_elements; i += block_size * dim_size) {
        local_sum += input[i];
    }

    // Block-wide reduction
    for (int offset = block_size / 2; offset > 0; offset >>= 1) {
        float temp = __shfl_down_sync(0xffffffff, local_sum, offset);
        local_sum += temp;
    }

    if (tid == 0) {
        output[grid_size] = local_sum;
    }
}

torch::Tensor sum_reduce_cuda(torch::Tensor input, int dim) {
    // Extract input dimensions and compute total elements
    auto sizes = input.sizes();
    int64_t dim_size = sizes[dim];
    int64_t num_elements = input.numel() / dim_size;

    // Create output tensor with same shape except reduced dimension
    std::vector<int64_t> output_sizes = sizes;
    output_sizes[dim] = 1;
    torch::Tensor output = torch::empty(output_sizes, input.options());

    // Determine grid and block dimensions
    int block_size = 256;
    int grid_size = num_elements;

    // Launch kernel
    sum_reduce_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements,
        dim_size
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