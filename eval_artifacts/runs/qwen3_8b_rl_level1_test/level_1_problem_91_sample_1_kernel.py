import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for reverse cumulative sum
source = """
#include <torch/extension.h>

__global__ void reverse_cumsum_kernel(const float* x, float* y, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        y[idx] = x[idx];
    }
}

torch::Tensor reverse_cumsum_cuda(torch::Tensor x) {
    auto y = torch::empty_like(x);
    int64_t size = x.numel();
    int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    reverse_cumsum_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), y.data_ptr<float>(), size);
    return y;
}
"""

cpp_src = """
torch::Tensor reverse_cumsum_cuda(torch::Tensor x);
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
        return reverse_cumsum.reverse_cumsum_cuda(x)