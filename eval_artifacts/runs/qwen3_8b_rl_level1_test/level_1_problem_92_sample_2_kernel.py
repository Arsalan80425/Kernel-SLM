import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for exclusive cumulative sum
source = """
#include <torch/extension.h>

__global__ void exclusive_cumsum_kernel(const float* input, float* output, int dim, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Handle 1D case
    output[idx] = idx == 0 ? 0.0f : input[idx - 1];
}

torch::Tensor exclusive_cumsum_cuda(torch::Tensor input, int dim) {
    auto output = torch::empty_like(input);
    int64_t size = input.numel();
    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    
    exclusive_cumsum_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        dim,
        size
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