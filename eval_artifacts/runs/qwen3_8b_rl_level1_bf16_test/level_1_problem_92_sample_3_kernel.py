import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused exclusive cumulative sum
source = """
#include <torch/extension.h>

__global__ void exclusive_cumsum_kernel(const float* input, float* output, int dim_size, int total_elements, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    // Calculate the linear index and decompose into dimension components
    int* indices = (int*)malloc(dim * sizeof(int));
    for (int i = 0; i < dim; ++i) indices[i] = 0;
    
    // Find the position along the dim dimension
    int pos = 0;
    for (int d = 0; d < dim; ++d) {
        pos = idx / dim_size;
        indices[d] = pos % dim_size;
        idx -= pos * dim_size;
        pos /= dim_size;
    }

    // Insert zero at the beginning of the dim dimension
    if (indices[dim] == 0) {
        output[idx] = 0.0f;
    } else {
        output[idx] = input[idx] + (indices[dim] > 0 ? output[idx - dim_size] : 0.0f);
    }

    free(indices);
}

torch::Tensor exclusive_cumsum_cuda(torch::Tensor input, int dim) {
    int total_elements = input.numel();
    int dim_size = input.size(dim);
    
    torch::Tensor output = torch::empty_like(input);
    
    const int block_size = 256;
    int num_blocks = (total_elements + block_size - 1) / block_size;
    
    exclusive_cumsum_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        dim_size,
        total_elements,
        dim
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