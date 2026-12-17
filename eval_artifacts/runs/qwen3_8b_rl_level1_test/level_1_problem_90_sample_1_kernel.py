import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused cumulative product
source = """
#include <torch/extension.h>

__global__ void cumprod_kernel(const float* input, float* output, int64_t dim, int64_t size, int64_t stride, int64_t outer_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    int64_t outer = idx / stride;
    int64_t inner = idx % stride;

    float product = 1.0f;

    for (int64_t i = 0; i < outer_size; ++i) {
        int64_t pos = outer * stride + inner;
        product *= input[pos];
        output[pos] = product;
    }
}

torch::Tensor cumprod_cuda(torch::Tensor input, int64_t dim) {
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dim() > 0, "Input must be at least 1D");

    int64_t size = input.size(dim);
    int64_t outer_size = 1;
    int64_t stride = input.stride(dim);

    for (int64_t i = 0; i < dim; ++i) {
        outer_size *= input.size(i);
    }
    for (int64_t i = dim + 1; i < input.dim(); ++i) {
        outer_size *= input.size(i);
    }

    torch::Tensor output = torch::empty_like(input);
    int64_t total_elements = input.numel();
    const int block_size = 256;
    int num_blocks = (total_elements + block_size - 1) / block_size;

    cumprod_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), dim, size, stride, outer_size);
    return output;
}
"""

cpp_src = """
torch::Tensor cumprod_cuda(torch::Tensor input, int64_t dim);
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