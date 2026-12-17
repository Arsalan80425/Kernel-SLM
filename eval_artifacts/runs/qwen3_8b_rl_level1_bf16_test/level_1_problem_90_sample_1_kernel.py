import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused cumulative product
source = """
#include <torch/extension.h>

__global__ void cumprod_kernel(const float* input, float* output, int dim_size, int dim_stride, int total_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    // Compute the position along the cumulative dimension
    const int pos = idx / dim_stride;
    const int offset = idx % dim_stride;

    // Load previous product (from the same position in previous slices)
    float prod = (pos > 0) ? output[(pos - 1) * dim_stride + offset] : 1.0f;

    // Multiply with current element
    const float val = input[idx];
    output[idx] = val * prod;
}

torch::Tensor cumprod_cuda(torch::Tensor input, int dim) {
    const int dim_size = input.size(dim);
    const int total_elements = input.numel();
    const int dim_stride = input.stride(dim);

    auto output = torch::empty_like(input);
    const int block_size = 256;
    const int grid_size = (total_elements + block_size - 1) / block_size;

    cumprod_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        dim_size,
        dim_stride,
        total_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor cumprod_cuda(torch::Tensor input, int dim);
"""

# Compile and load the CUDA extension
cumprod_ext = load_inline(
    name='cumprod_ext',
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
        return cumprod_ext.cumprod_cuda(x, self.dim)