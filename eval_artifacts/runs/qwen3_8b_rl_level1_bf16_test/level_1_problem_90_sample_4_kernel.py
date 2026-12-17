import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused cumulative product
source = """
#include <torch/extension.h>

__global__ void cumprod_kernel(const float *input, float *output, int dim_size, int total_elements, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    // Calculate the stride for the non-dim dimensions
    int stride = 1;
    for (int i = 0; i < dim; ++i) stride *= input->size(i);
    for (int i = dim + 1; i < input->dim(); ++i) stride *= input->size(i);

    // Compute cumulative product for the current row
    float product = 1.0f;
    for (int i = 0; i < dim_size; ++i) {
        int pos = idx + i * stride;
        if (pos >= total_elements) break;
        product *= input[pos];
        output[pos] = product;
    }
}

torch::Tensor cumprod_cuda(torch::Tensor input, int dim) {
    auto output = torch::empty_like(input);
    int dim_size = input.size(dim);
    int total_elements = input.numel();
    int block_size = 256;
    int num_blocks = (total_elements + block_size - 1) / block_size;
    cumprod_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), dim_size, total_elements, dim);
    return output;
}
"""

cpp_src = """
torch::Tensor cumprod_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
cumprod_cuda = load_inline(
    name='cumprod_cuda',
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
        return cumprod_cuda.cumprod_cuda(x, self.dim)