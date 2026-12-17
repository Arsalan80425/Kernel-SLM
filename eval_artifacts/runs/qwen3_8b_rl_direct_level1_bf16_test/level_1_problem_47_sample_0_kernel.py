import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for sum reduction
source = """
#include <torch/extension.h>

__global__ void sum_reduce_kernel(const float* input, float* output, int dim_size, int total_elements, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    int* indices = new int[dim];
    int remaining = idx;
    for (int i = 0; i < dim; ++i) {
        indices[i] = remaining % dim_size;
        remaining /= dim_size;
    }

    float sum = 0.0f;
    for (int i = 0; i < dim_size; ++i) {
        int pos = idx;
        for (int j = 0; j < dim; ++j) {
            if (j == i) continue;
            pos = pos / dim_size * dim_size + indices[j] * dim_size + i;
        }
        sum += input[pos];
    }

    output[idx] = sum;
    delete[] indices;
}

torch::Tensor sum_reduce_cuda(torch::Tensor input, int dim) {
    int dim_size = input.size(dim);
    int total_elements = input.numel() / dim_size;
    torch::Tensor output = torch::empty({total_elements}, input.options());

    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    sum_reduce_kernel<<<grid_size, block_size>>>(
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
torch::Tensor sum_reduce_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
sum_reduce_extension = load_inline(
    name='sum_reduce_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['sum_reduce_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return sum_reduce_extension.sum_reduce_cuda(x, self.dim)