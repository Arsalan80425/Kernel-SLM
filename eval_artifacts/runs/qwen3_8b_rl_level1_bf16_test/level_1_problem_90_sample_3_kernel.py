import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused cumulative product
source = """
#include <torch/extension.h>

__global__ void cumprod_kernel(const float* input, float* output, int dim, int64_t size, const int64_t* strides, int64_t stride_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Compute index along cumprod dimension
    int64_t idx_cumprod = idx / stride_dim;
    int64_t remainder = idx % stride_dim;

    // Compute product of elements along cumprod dimension up to idx_cumprod
    float product = 1.0f;
    for (int64_t i = 0; i <= idx_cumprod; ++i) {
        int64_t new_idx = idx_cumprod * stride_dim + remainder;
        product *= input[new_idx];
        idx_cumprod = new_idx / stride_dim;
        remainder = new_idx % stride_dim;
    }
    
    output[idx] = product;
}

torch::Tensor cumprod_cuda(torch::Tensor input, int64_t dim) {
    auto output = torch::empty_like(input);
    int64_t size = input.numel();
    int64_t stride_dim = input.strides()[dim];
    
    const int64_t* strides = input.strides().data_ptr<int64_t>();
    
    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    
    cumprod_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        dim,
        size,
        strides,
        stride_dim
    );
    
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