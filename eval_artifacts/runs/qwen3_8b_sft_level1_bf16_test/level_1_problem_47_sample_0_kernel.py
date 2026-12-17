import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for sum reduction along specified dimension
source = """
#include <torch/extension.h>

__global__ void sum_reduce_kernel(const float* input, float* output, int dim, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    int64_t total_elements = 1;
    for (int i = 0; i < dim; ++i) total_elements *= input->size(i);
    for (int i = dim; i < input->dim(); ++i) total_elements *= input->size(i);

    int64_t elements_per_thread = total_elements / size;
    int64_t start_idx = idx * elements_per_thread;
    int64_t end_idx = start_idx + elements_per_thread;

    float sum = 0.0f;
    for (int64_t i = start_idx; i < end_idx; ++i) {
        sum += input[i];
    }

    atomicAdd(output + idx, sum);
}

torch::Tensor sum_reduce_cuda(torch::Tensor input, int dim) {
    int64_t size = input.size(dim);
    torch::Tensor output = torch::empty({size}, input.options());

    int64_t total_elements = 1;
    for (int i = 0; i < input.dim(); ++i) total_elements *= input.size(i);

    int block_size = 256;
    int grid_size = (size + block_size - 1) / block_size;

    sum_reduce_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        dim,
        total_elements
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