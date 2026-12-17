import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for argmax
source = """
#include <torch/extension.h>

__global__ void argmax_kernel(const float *input, int *output, int dim, int64_t size, int64_t stride_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    int64_t *ptr = (int64_t *)&input[idx * stride_dim];
    float max_val = -INFINITY;
    int max_idx = 0;
    
    for (int i = 0; i < stride_dim; ++i) {
        float val = ptr[i];
        if (val > max_val) {
            max_val = val;
            max_idx = i;
        }
    }
    
    output[idx] = max_idx;
}

torch::Tensor argmax_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(dim >= 0 && dim < input.dim(), "Invalid dimension");

    int64_t size = input.size(dim);
    int64_t stride_dim = input.stride(dim);

    torch::Tensor output = torch::empty(size, input.options().dtype(torch::kInt64));
    int64_t total_elements = output.numel();
    
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    argmax_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<int64_t>(),
        dim,
        total_elements,
        stride_dim
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor argmax_cuda(torch::Tensor input, int dim);
"""

# Compile and load the CUDA extension
argmax_ext = load_inline(
    name='argmax_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['argmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return argmax_ext.argmax_cuda(x, self.dim)