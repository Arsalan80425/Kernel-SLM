import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for reverse cumulative sum
source = """
#include <torch/extension.h>

__global__ void reverse_cumsum_kernel(const float* input, float* output, int size, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Calculate mirrored index along the given dimension
    int mirrored_idx = idx;
    for (int i = 0; i < dim; ++i) {
        mirrored_idx /= size;
        mirrored_idx %= size;
    }

    // Compute cumulative sum from mirrored_idx to end
    float sum = 0.0f;
    for (int i = mirrored_idx; i < size; ++i) {
        sum += input[i];
    }
    output[idx] = sum;
}

torch::Tensor reverse_cumsum_cuda(torch::Tensor input, int dim) {
    auto output = torch::empty_like(input);
    int64_t size = input.numel();
    int64_t block_size = 256;
    int64_t grid_size = (size + block_size - 1) / block_size;
    
    reverse_cumsum_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        size,
        dim
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor reverse_cumsum_cuda(torch::Tensor input, int dim);
"""

# Compile and load the CUDA extension
reverse_cumsum = load_inline(
    name='reverse_cumsum',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['reverse_cumsum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return reverse_cumsum.reverse_cumsum_cuda(x, self.dim)