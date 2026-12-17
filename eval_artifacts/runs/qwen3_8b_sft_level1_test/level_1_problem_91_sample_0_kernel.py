import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for reverse cumulative sum
source = """
#include <torch/extension.h>

__global__ void reverse_cumsum_kernel(const float* input, float* output, int N, int dim_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    int64_t* input_indices = new int64_t[dim_size];
    int64_t* output_indices = new int64_t[dim_size];

    // Calculate original indices
    int64_t val = idx;
    for (int i = dim_size - 1; i >= 0; --i) {
        input_indices[i] = val % dim_size;
        val /= dim_size;
    }

    // Calculate reversed indices
    val = idx;
    for (int i = dim_size - 1; i >= 0; --i) {
        output_indices[i] = val % dim_size;
        val /= dim_size;
    }

    // Compute cumulative sum
    float sum = 0.0f;
    for (int i = 0; i < dim_size; ++i) {
        sum += input[input_indices[i]];
        output[output_indices[i]] = sum;
    }

    delete[] input_indices;
    delete[] output_indices;
}

torch::Tensor reverse_cumsum_cuda(torch::Tensor x, int dim) {
    int64_t dim_size = x.size(dim);
    int64_t total_elements = x.numel();
    
    torch::Tensor output = torch::empty_like(x);
    
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    reverse_cumsum_kernel<<<grid_size, block_size>>>(
        x.data_ptr<float>(),
        output.data_ptr<float>(),
        total_elements,
        dim_size
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor reverse_cumsum_cuda(torch::Tensor x, int dim);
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