import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for masked cumulative sum
source = """
#include <torch/extension.h>

__global__ void masked_cumsum_kernel(const float* x, const bool* mask, float* output, 
                                    int dim_size, int outer_size, int inner_size) {
    int outer_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (outer_idx >= outer_size) return;

    float* block_sum = shared_memory<float>(32);
    int num_warps = (blockDim.x + 31) / 32;
    
    // Compute base index for outer dimension
    int base_idx = outer_idx * dim_size * inner_size;
    float running_sum = 0.0f;
    
    // Process all elements along dim
    for (int i = 0; i < dim_size; ++i) {
        int idx = base_idx + i * inner_size;
        if (mask[idx]) {
            running_sum += x[idx];
        }
    }
    
    // Block-wide reduction
    for (int offset = num_warps/2; offset > 0; offset /= 2) {
        if (threadIdx.x < offset) {
            running_sum += block_sum[threadIdx.x + offset];
        }
        __syncthreads();
        block_sum[threadIdx.x] = running_sum;
        running_sum = block_sum[threadIdx.x];
    }
    
    if (threadIdx.x == 0) {
        block_sum[0] = running_sum;
    }
    __syncthreads();
    
    output[outer_idx] = block_sum[0];
}

torch::Tensor masked_cumsum_cuda(torch::Tensor x, torch::Tensor mask, int dim) {
    TORCH_CHECK(x.dim() == mask.dim(), "Input and mask must have the same number of dimensions");
    TORCH_CHECK(x.sizes() == mask.sizes(), "Input and mask must have the same shape");
    
    int dim_size = x.size(dim);
    int outer_size = 1;
    int inner_size = 1;
    
    // Compute outer and inner dimensions
    for (int i = 0; i < x.dim(); ++i) {
        if (i == dim) continue;
        outer_size *= x.size(i);
        inner_size *= x.size(i);
    }
    
    auto output = torch::empty({outer_size}, x.options());
    int block_size = 256;
    int grid_size = outer_size;
    
    masked_cumsum_kernel<<<grid_size, block_size>>>(
        x.const_data_ptr<float>(),
        mask.const_data_ptr<bool>(),
        output.mutable_data_ptr<float>(),
        dim_size,
        outer_size,
        inner_size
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
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, mask):
        return masked_cumsum.masked_cumsum_cuda(x, mask, self.dim)