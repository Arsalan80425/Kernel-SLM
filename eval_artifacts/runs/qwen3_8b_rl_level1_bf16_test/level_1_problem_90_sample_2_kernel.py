import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused cumulative product
source = """
#include <torch/extension.h>

__global__ void cumprod_kernel(const float *input, float *output, int dim_size, int num_elements, int stride_dim, int *block_offsets) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_elements) return;

    int *block_offset = &block_offsets[tid];
    int idx = *block_offset;

    float product = 1.0f;
    for (int i = 0; i < dim_size; ++i) {
        int pos = idx + i * stride_dim;
        product *= input[pos];
        output[pos] = product;
    }
}

torch::Tensor cumprod_cuda(torch::Tensor input, int dim) {
    int dim_size = input.size(dim);
    int num_elements = input.numel();
    int stride_dim = input.stride(dim);

    auto output = torch::empty_like(input);
    int block_size = 256;
    int num_blocks = (num_elements + block_size - 1) / block_size;

    // Precompute block offsets for each element
    torch::Tensor block_offsets = torch::zeros(num_elements, torch::kInt32);
    for (int i = 0; i < num_elements; ++i) {
        block_offsets[i] = i;
    }

    cumprod_kernel<<<num_blocks, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        dim_size,
        num_elements,
        stride_dim,
        block_offsets.const_data_ptr<int>()
    );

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