import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for reverse cumulative sum
source = """
#include <torch/extension.h>

__global__ void reverse_cumsum_kernel(const float* input, float* output, int dim_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dim_size) return;

    float sum = 0.0f;
    for (int i = idx; i < dim_size; i += blockDim.x * gridDim.x) {
        sum += input[i];
        output[i] = sum;
    }
}

torch::Tensor reverse_cumsum_cuda(torch::Tensor input, int dim) {
    int dim_size = input.size(dim);
    auto output = torch::empty_like(input);
    int block_size = 256;
    int num_blocks = (dim_size + block_size - 1) / block_size;
    reverse_cumsum_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), dim_size);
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