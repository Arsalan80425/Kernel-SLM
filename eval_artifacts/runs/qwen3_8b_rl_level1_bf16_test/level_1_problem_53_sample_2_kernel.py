import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused min reduction
source = """
#include <torch/extension.h>

__global__ void min_reduction_kernel(const float* input, float* output, int dim, int64_t size, int64_t total_elements) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int block_size = blockDim.x;

    float min_val = INFINITY;

    // Process each element in the row (or column, depending on dim)
    for (int i = tid; i < size; i += block_size) {
        const int64_t index = row * size + i;
        min_val = fminf(min_val, input[index]);
    }

    // Block-wide reduction
    for (int offset = block_size/2; offset > 0; offset >>= 1) {
        float other = __shfl_down_sync(0xffffffff, min_val, offset);
        min_val = fminf(min_val, other);
    }

    // Write result if this thread is the first in the block
    if (tid == 0) {
        output[row] = min_val;
    }
}

torch::Tensor min_reduction_cuda(torch::Tensor input, int dim) {
    const int64_t size = input.size(dim);
    const int64_t total_elements = input.numel();

    // Determine grid and block dimensions
    const int64_t grid_size = size;
    const int block_size = 256;

    // Create output tensor with shape reduced along dim
    auto output = torch::empty({size}, input.options());

    min_reduction_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        dim,
        size,
        total_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor min_reduction_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
min_reduction = load_inline(
    name='min_reduction',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['min_reduction_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return min_reduction.min_reduction_cuda(x, self.dim)