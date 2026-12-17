import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused cumulative product
source = """
#include <torch/extension.h>

__global__ void cumprod_kernel(const float* input, float* output, int dim, int size, int stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    int64_t* indices = new int64_t[dim];
    int64_t* current = indices;
    int64_t remaining = idx;
    for (int i = dim - 1; i >= 0; --i) {
        *current++ = remaining % stride[i];
        remaining /= stride[i];
    }

    float product = 1.0f;
    for (int i = 0; i < dim; ++i) {
        product *= input[indices[i]];
    }
    output[idx] = product;

    delete[] indices;
}

torch::Tensor cumprod_cuda(torch::Tensor input, int dim) {
    auto output = torch::empty_like(input);
    int64_t size = input.numel();
    int64_t stride = input.stride(dim);
    int64_t block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    cumprod_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), dim, size, stride);
    return output;
}
"""

cpp_src = """
torch::Tensor cumprod_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
cumprod_extension = load_inline(
    name='cumprod_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['cumprod_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return cumprod_extension.cumprod_cuda(x, self.dim)