import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for exclusive cumulative sum
source = """
#include <torch/extension.h>

__global__ void exclusive_cumsum_kernel(const float* input, float* output, int64_t dim_size) {
    const int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dim_size) return;

    // Compute index for original tensor
    const int64_t original_idx = idx;

    // Compute exclusive cumulative sum
    float sum = 0.0f;
    for (int64_t i = 0; i < idx; ++i) {
        sum += input[i];
    }
    output[idx] = sum;
}

torch::Tensor exclusive_cumsum_cuda(torch::Tensor input, int64_t dim) {
    // Create output tensor with same shape as input
    torch::Tensor output = torch::empty_like(input);
    
    // Get dimension size
    int64_t dim_size = input.size(dim);
    
    // Launch kernel
    const int block_size = 256;
    const int num_blocks = (dim_size + block_size - 1) / block_size;
    
    exclusive_cumsum_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        dim_size
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor exclusive_cumsum_cuda(torch::Tensor input, int64_t dim);
"""

# Load the CUDA extension
exclusive_cumsum = load_inline(
    name='exclusive_cumsum',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['exclusive_cumsum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return exclusive_cumsum.exclusive_cumsum_cuda(x, self.dim)