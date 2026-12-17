import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for exclusive cumulative sum
source = """
#include <torch/extension.h>

__global__ void exclusive_cumsum_kernel(const float* input, float* output, int64_t dim_size, int64_t total_elements) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    int64_t current_idx = idx;
    float sum = 0.0f;

    for (int64_t i = 0; i < dim_size; ++i) {
        sum += input[current_idx];
        current_idx += dim_size;
    }

    output[idx] = sum;
}

torch::Tensor exclusive_cumsum_cuda(torch::Tensor input, int64_t dim) {
    int64_t total_elements = input.numel();
    int64_t dim_size = input.size(dim);
    
    auto output = torch::empty_like(input);
    
    int64_t block_size = 256;
    int64_t grid_size = (total_elements + block_size - 1) / block_size;
    
    exclusive_cumsum_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        dim_size,
        total_elements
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
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return exclusive_cumsum.exclusive_cumsum_cuda(x, self.dim)