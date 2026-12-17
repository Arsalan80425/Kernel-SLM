import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused cumulative sum along a specified dimension
source = """
#include <torch/extension.h>

__global__ void cumsum_kernel(const float* input, float* output, int64_t size, int64_t dim_size) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    int64_t linear_idx = idx;
    int64_t remainder = linear_idx % dim_size;
    int64_t quotient = linear_idx / dim_size;

    if (remainder == 0) {
        output[linear_idx] = input[linear_idx];
    } else {
        output[linear_idx] = output[quotient * dim_size] + input[linear_idx];
    }
}

torch::Tensor cumsum_cuda(torch::Tensor input, int64_t dim) {
    auto sizes = input.sizes();
    int64_t dim_size = sizes[dim];
    sizes[dim] = 1;
    auto output = torch::empty_like(input);
    
    int64_t size = input.numel();
    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    
    cumsum_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        size,
        dim_size
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor cumsum_cuda(torch::Tensor input, int64_t dim);
"""

# Compile and load the CUDA extension
cumsum_extension = load_inline(
    name='cumsum_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['cumsum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return cumsum_extension.cumsum_cuda(x, self.dim)