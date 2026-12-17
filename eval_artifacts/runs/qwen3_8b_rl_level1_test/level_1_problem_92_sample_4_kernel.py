import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for exclusive cumulative sum
source = """
#include <torch/extension.h>

__global__ void exclusive_cumsum_kernel(const float* input, float* output, int64_t size, int64_t dim) {
    const int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Compute the offset to the start of the current row/column
    int64_t row_start = idx / dim;
    int64_t col_offset = idx % dim;

    // First element is zero
    if (col_offset == 0) {
        output[idx] = 0.0f;
    } else {
        // Sum previous elements in the row
        float sum = 0.0f;
        for (int64_t i = 0; i < col_offset; ++i) {
            sum += input[row_start * dim + i];
        }
        output[idx] = sum;
    }
}

torch::Tensor exclusive_cumsum_cuda(torch::Tensor input, int64_t dim) {
    auto output = torch::empty_like(input);
    const int64_t size = input.numel();
    const int64_t dim_size = input.size(dim);

    const int64_t block_size = 256;
    const int64_t grid_size = (size + block_size - 1) / block_size;

    exclusive_cumsum_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), size, dim);

    return output;
}
"""

cpp_src = """
torch::Tensor exclusive_cumsum_cuda(torch::Tensor input, int64_t dim);
"""

# Compile and load the CUDA extension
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