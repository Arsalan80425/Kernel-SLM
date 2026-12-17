import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for masked cumulative sum
source = """
#include <torch/extension.h>

__global__ void masked_cumsum_kernel(const float* x, const bool* mask, float* output, int dim_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < dim_size) {
        float sum = 0.0f;
        for (int i = 0; i <= idx; ++i) {
            if (mask[i]) {
                sum += x[i];
            }
        }
        output[idx] = sum;
    }
}

torch::Tensor masked_cumsum_cuda(torch::Tensor x, torch::Tensor mask) {
    TORCH_CHECK(x.dim() == 1, "Input tensor must be 1D");
    TORCH_CHECK(mask.dim() == 1, "Mask tensor must be 1D");
    TORCH_CHECK(x.sizes()[0] == mask.sizes()[0], "Input and mask must have the same size");
    
    auto output = torch::empty_like(x);
    int64_t dim_size = x.numel();
    
    const int block_size = 256;
    int num_blocks = (dim_size + block_size - 1) / block_size;
    
    masked_cumsum_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        mask.data_ptr<bool>(),
        output.data_ptr<float>(),
        dim_size
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor masked_cumsum_cuda(torch::Tensor x, torch::Tensor mask);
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
        return masked_cumsum.masked_cumsum_cuda(x, mask)