import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for masked cumulative sum
source = """
#include <torch/extension.h>

__global__ void masked_cumsum_kernel(const float* x, const bool* mask, float* output, int dim_size, int stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dim_size) return;

    output[idx] = 0.0f;
    float sum = 0.0f;
    for (int i = 0; i < stride; ++i) {
        int pos = idx * stride + i;
        sum += mask[pos] ? x[pos] : 0.0f;
        output[pos] = sum;
    }
}

torch::Tensor masked_cumsum_cuda(torch::Tensor x, torch::Tensor mask, int dim) {
    TORCH_CHECK(dim >= 0 && dim < x.dim(), "Invalid dimension");
    int64_t dim_size = x.size(dim);
    int64_t stride = 1;
    for (int i = 0; i < dim; ++i) stride *= x.size(i);
    for (int i = dim + 1; i < x.dim(); ++i) stride *= x.size(i);

    auto output = torch::empty_like(x);
    int block_size = 256;
    int num_blocks = (dim_size + block_size - 1) / block_size;
    masked_cumsum_kernel<<<num_blocks, block_size>>>(
        x.const_data_ptr<float>(),
        mask.const_data_ptr<bool>(),
        output.mutable_data_ptr<float>(),
        dim_size,
        stride
    );
    return output;
}
"""

cpp_src = """
torch::Tensor masked_cumsum_cuda(torch::Tensor x, torch::Tensor mask, int dim);
"""

# Compile and load the CUDA extension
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