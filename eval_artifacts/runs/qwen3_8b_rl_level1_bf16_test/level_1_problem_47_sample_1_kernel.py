import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused sum reduction
source = """
#include <torch/extension.h>

__global__ void sum_reduce_kernel(const float* input, float* output, int dim1, int batch_size, int dim2) {
    int output_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (output_index >= batch_size * dim2) return;

    int b = output_index / dim2;
    int d2 = output_index % dim2;

    float sum = 0.0f;
    for (int i = d2; i < dim1; i += blockDim.x * gridDim.x) {
        int input_idx = b * dim1 * dim2 + i * dim2 + d2;
        sum += input[input_idx];
    }

    output[output_index] = sum;
}

torch::Tensor sum_reduce_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(input.dim() == 3, "Input must be 3-dimensional");
    TORCH_CHECK(dim == 1, "Only dim=1 is supported");

    int batch_size = input.size(0);
    int dim1 = input.size(1);
    int dim2 = input.size(2);

    auto output = torch::empty({batch_size, 1, dim2}, input.options());

    int num_output_elements = batch_size * dim2;
    const int block_size = 256;
    int grid_size = (num_output_elements + block_size - 1) / block_size;

    sum_reduce_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        dim1,
        batch_size,
        dim2
    );

    return output;
}
"""

cpp_src = """
torch::Tensor sum_reduce_cuda(torch::Tensor input, int dim);
"""

# Compile and load the CUDA extension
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