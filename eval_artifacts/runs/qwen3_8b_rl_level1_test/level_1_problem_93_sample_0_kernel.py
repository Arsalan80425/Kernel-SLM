import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for masked cumulative sum
source = """
#include <torch/extension.h>

__global__ void masked_cumsum_kernel(const float* x, const unsigned char* mask, float* output, int dim, int64_t input_size, const int64_t* strides) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= input_size) return;

    // Calculate slice indices
    int64_t* slice_dims = (int64_t*)malloc(dim * sizeof(int64_t));
    for (int i = 0; i < dim; ++i) {
        slice_dims[i] = strides[i];
    }

    // Compute cumulative sum with mask
    float sum = 0.0f;
    for (int64_t i = idx; i < input_size; i += blockDim.x * gridDim.x) {
        int64_t* s = (int64_t*)&i;
        for (int d = 0; d < dim; ++d) {
            s[d] = i / slice_dims[d] % strides[d];
        }
        
        int64_t x_idx = i;
        for (int d = 0; d < dim; ++d) {
            x_idx -= s[d] * slice_dims[d];
        }
        
        if (mask[x_idx]) {
            sum += x[x_idx];
        }
        
        output[i] = sum;
    }

    free(slice_dims);
}

torch::Tensor masked_cumsum_cuda(torch::Tensor x, torch::Tensor mask, int dim) {
    TORCH_CHECK(x.dim() == mask.dim(), "Input and mask must have the same number of dimensions");
    TORCH_CHECK(x.sizes() == mask.sizes(), "Input and mask must have the same shape");
    
    auto input_size = x.numel();
    auto output = torch::empty_like(x);
    
    int64_t* strides = (int64_t*)malloc(dim * sizeof(int64_t));
    for (int d = 0; d < dim; ++d) {
        strides[d] = x.stride(d);
    }

    const int block_size = 256;
    int grid_size = (input_size + block_size - 1) / block_size;
    
    masked_cumsum_kernel<<<grid_size, block_size>>>(
        x.const_data_ptr<float>(),
        mask.const_data_ptr<unsigned char>(),
        output.mutable_data_ptr<float>(),
        dim,
        input_size,
        strides
    );

    free(strides);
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