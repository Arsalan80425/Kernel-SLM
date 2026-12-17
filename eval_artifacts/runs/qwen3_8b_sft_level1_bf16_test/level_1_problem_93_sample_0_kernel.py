import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for masked cumulative sum
source = """
#include <torch/extension.h>

__global__ void masked_cumsum_kernel(const float* x, const bool* mask, float* output, 
                                    int64_t num_elements, int64_t stride, int64_t offset, 
                                    int64_t dim_size) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    int64_t i = idx / stride;
    int64_t j = idx % stride;

    float sum = 0.0f;
    for (int64_t k = 0; k < dim_size; ++k) {
        int64_t pos = i * stride + j + k * offset;
        if (k < dim_size && mask[pos]) {
            sum += x[pos];
        }
    }
    output[idx] = sum;
}

torch::Tensor masked_cumsum_cuda(torch::Tensor x, torch::Tensor mask, int64_t dim) {
    int64_t num_elements = x.numel();
    int64_t stride = x.stride(dim);
    int64_t offset = x.stride(dim) * (x.size(dim) - 1);
    torch::Tensor output = torch::empty_like(x);
    
    const int block_size = 256;
    int num_blocks = (num_elements + block_size - 1) / block_size;
    
    masked_cumsum_kernel<<<num_blocks, block_size>>>(
        x.const_data_ptr<float>(),
        mask.const_data_ptr<bool>(),
        output.mutable_data_ptr<float>(),
        num_elements,
        stride,
        offset,
        x.size(dim)
    );
    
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