import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for reverse cumulative sum
source = """
#include <torch/extension.h>

__global__ void reverse_cumsum_kernel(const float* input, float* output, int total_elements, int dim_size, const int* strides) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    int position = idx / dim_size;
    int remainder = idx % dim_size;

    // Compute position in original tensor along dim
    int original_position = position;
    for (int i = dim_size - 1; i > 0; --i) {
        original_position /= strides[i];
        original_position *= strides[i];
        original_position += remainder;
        remainder = idx % strides[i];
    }

    // Compute cumulative sum in reverse
    float sum = 0.0f;
    for (int i = remainder; i < dim_size; ++i) {
        sum += input[original_position + i * strides[i]];
    }
    output[idx] = sum;
}

torch::Tensor reverse_cumsum_cuda(torch::Tensor input, int dim) {
    auto output = torch::empty_like(input);
    int total_elements = input.numel();
    int dim_size = input.size(dim);
    const int* strides = input.strides().data_ptr<int64_t>();

    const int block_size = 256;
    int num_blocks = (total_elements + block_size - 1) / block_size;

    reverse_cumsum_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        total_elements,
        dim_size,
        strides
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