import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for masked cumulative sum
source = """
#include <torch/extension.h>

__global__ void masked_cumsum_kernel(const float* x, const bool* mask, float* output, int64_t dim_size, int64_t stride) {
    const int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dim_size) return;

    float sum = 0.0f;
    for (int64_t i = 0; i <= idx; ++i) {
        const int64_t pos = i * stride;
        sum += (mask[pos] ? x[pos] : 0.0f);
    }
    output[idx] = sum;
}

torch::Tensor masked_cumsum_cuda(torch::Tensor x, torch::Tensor mask, int64_t dim) {
    TORCH_CHECK(x.dim() > dim, "Dimension out of range (dim=", dim, ") for input of dimension ", x.dim());
    TORCH_CHECK(mask.dim() > dim, "Dimension out of range (dim=", dim, ") for mask of dimension ", mask.dim());
    TORCH_CHECK(x.sizes(dim) == mask.sizes(dim), "Size mismatch along dimension ", dim);

    const int64_t dim_size = x.size(dim);
    auto output = torch::empty_like(x);
    const int64_t stride = x.stride(dim);

    const int block_size = 256;
    const int num_blocks = (dim_size + block_size - 1) / block_size;
    masked_cumsum_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), mask.data_ptr<bool>(), output.data_ptr<float>(), dim_size, stride);
    return output;
}
"""

cpp_src = """
torch::Tensor masked_cumsum_cuda(torch::Tensor x, torch::Tensor mask, int64_t dim);
"""

# Load the CUDA extension
masked_cumsum = load_inline(
    name='masked_cumsum',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['masked_cumsum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, mask):
        return masked_cumsum.masked_cumsum_cuda(x, mask, self.dim)