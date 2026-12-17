import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused reverse cumulative sum
source = """
#include <torch/extension.h>

__global__ void reverse_cumsum_kernel(const float* input, float* output, int64_t size, int64_t stride, int64_t num_elements) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    float sum = 0.0f;
    for (int64_t i = idx; i < size; i += stride) {
        sum += input[i];
        output[i] = sum;
    }
}

torch::Tensor reverse_cumsum_cuda(torch::Tensor input, int64_t dim) {
    int64_t size = input.size(dim);
    int64_t stride = input.stride(dim);
    int64_t num_elements = input.numel() / size;

    torch::Tensor output = torch::empty_like(input);
    int64_t block_size = 256;
    int64_t grid_size = (num_elements + block_size - 1) / block_size;

    reverse_cumsum_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        size,
        stride,
        num_elements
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