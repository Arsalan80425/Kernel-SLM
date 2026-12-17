import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused sum reduction
source = """
#include <torch/extension.h>

__global__ void sum_reduce_kernel(const float *input, float *output, int batch_size, int dim1, int dim2, int stride_dim1) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int batch = idx / dim2;
    int d2 = idx % dim2;

    if (batch >= batch_size || d2 >= dim2) return;

    float sum = 0.0f;
    for (int i = 0; i < dim1; ++i) {
        sum += input[batch * stride_dim1 * dim2 + i * stride_dim1 + d2];
    }
    output[idx] = sum;
}

torch::Tensor sum_reduce_cuda(torch::Tensor input, int dim) {
    int batch_size = input.size(0);
    int dim1 = input.size(dim);
    int dim2 = 1;
    for (int i = 0; i < input.dim(); ++i) {
        if (i != dim) dim2 *= input.size(i);
    }

    auto output = torch::empty({batch_size, dim2}, input.options());
    int total_elements = batch_size * dim2;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    sum_reduce_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        dim1,
        dim2,
        input.stride(dim)
    );

    return output;
}
"""

cpp_src = """
torch::Tensor sum_reduce_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
sum_reduce = load_inline(
    name='sum_reduce',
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
        return sum_reduce.sum_reduce_cuda(x, self.dim)