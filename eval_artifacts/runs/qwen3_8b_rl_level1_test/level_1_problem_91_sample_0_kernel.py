import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for reverse cumulative sum
source = """
#include <torch/extension.h>

__global__ void reverse_cumsum_kernel(const float* input, float* output, int64_t dim_size, int64_t stride, int64_t total_elements) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    float sum = 0.0f;
    int64_t i = idx;
    for (int64_t j = 0; j < dim_size; ++j) {
        int64_t pos = i - j * stride;
        if (pos < 0) break;
        sum += input[pos];
        output[pos] = sum;
    }
}

torch::Tensor reverse_cumsum_cuda(torch::Tensor input, int64_t dim) {
    auto output = torch::empty_like(input);
    int64_t total_elements = input.numel();
    int64_t dim_size = input.size(dim);
    int64_t stride = input.stride(dim);

    const int block_size = 256;
    int num_blocks = (total_elements + block_size - 1) / block_size;

    reverse_cumsum_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        dim_size,
        stride,
        total_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor reverse_cumsum_cuda(torch::Tensor input, int64_t dim);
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