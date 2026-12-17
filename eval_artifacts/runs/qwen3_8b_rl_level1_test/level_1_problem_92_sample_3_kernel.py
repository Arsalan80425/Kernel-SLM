import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for exclusive cumulative sum
source = """
#include <torch/extension.h>

__global__ void exclusive_cumsum_kernel(const float* input, float* output, int dim_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < dim_size) {
        output[idx] = input[idx];
    }
}

torch::Tensor exclusive_cumsum_cuda(torch::Tensor input, int dim) {
    // Create a tensor with the same shape as input
    torch::Tensor output = torch::empty_like(input);
    
    // Get the size along the specified dimension
    int dim_size = input.size(dim);
    
    // Launch kernel with one block per element along the dim
    int num_blocks = dim_size;
    int threads_per_block = 256;
    exclusive_cumsum_kernel<<<num_blocks, threads_per_block>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), dim_size
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor exclusive_cumsum_cuda(torch::Tensor input, int dim);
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