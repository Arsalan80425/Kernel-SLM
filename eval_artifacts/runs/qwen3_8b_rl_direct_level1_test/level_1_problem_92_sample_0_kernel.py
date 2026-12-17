import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for exclusive cumulative sum
source = """
#include <torch/extension.h>

__global__ void exclusive_cumsum_kernel(const float* input, float* output, int dim_size, int total_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    int64_t* indices = new int64_t[dim_size];
    int64_t val = idx;
    for (int i = dim_size - 1; i >= 0; --i) {
        indices[i] = val % dim_size;
        val /= dim_size;
    }

    int64_t pos = 0;
    for (int i = 0; i < dim_size; ++i) {
        pos = pos * dim_size + indices[i];
    }

    output[pos] = (pos == 0) ? 0.0f : input[pos - 1];
    delete[] indices;
}

torch::Tensor exclusive_cumsum_cuda(torch::Tensor input, int dim) {
    int64_t total_elements = input.numel();
    int64_t dim_size = input.size(dim);
    torch::Tensor output = torch::empty_like(input);

    int block_size = 256;
    int num_blocks = (total_elements + block_size - 1) / block_size;

    exclusive_cumsum_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        dim_size,
        total_elements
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