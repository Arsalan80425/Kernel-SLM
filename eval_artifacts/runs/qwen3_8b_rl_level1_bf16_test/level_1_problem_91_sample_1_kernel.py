import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for reverse cumulative sum
source = """
#include <torch/extension.h>

__global__ void reverse_cumsum_kernel(const float* input, float* output, int dim_size, int total_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    int pos = idx;
    float sum = 0.0f;

    for (int i = 0; i < dim_size; ++i) {
        int original_pos = pos;
        int new_pos = original_pos;

        // Apply reverse index
        int d = original_pos % dim_size;
        int q = original_pos / dim_size;
        new_pos = q * dim_size + (dim_size - 1 - d);

        sum += input[new_pos];
        output[original_pos] = sum;
        pos -= dim_size;
    }
}

torch::Tensor reverse_cumsum_cuda(torch::Tensor input, int dim) {
    int dim_size = input.size(dim);
    int total_elements = input.numel();
    torch::Tensor output = torch::empty_like(input);

    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    reverse_cumsum_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        dim_size,
        total_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor reverse_cumsum_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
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