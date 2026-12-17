import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused argmax
source = """
#include <torch/extension.h>

__global__ void argmax_kernel(const float* input, float* output, int input_size, int dim_size, int stride_dim, int stride_rest) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= input_size) return;

    const float* row_ptr = input + idx * stride_rest;
    float max_val = -INFINITY;
    int max_idx = 0;

    for (int i = 0; i < dim_size; ++i) {
        float val = row_ptr[i * stride_dim];
        if (val > max_val) {
            max_val = val;
            max_idx = i;
        }
    }

    output[idx] = max_idx;
}

torch::Tensor argmax_cuda(torch::Tensor input, int dim) {
    int64_t input_size = input.numel();
    int64_t dim_size = input.size(dim);
    int64_t stride_dim = input.stride(dim);
    int64_t stride_rest = input.stride(dim) * dim_size;

    torch::Tensor output = torch::empty({input_size}, input.options());

    const int block_size = 256;
    int num_blocks = (input_size + block_size - 1) / block_size;

    argmax_kernel<<<num_blocks, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input_size,
        dim_size,
        stride_dim,
        stride_rest
    );

    return output;
}
"""

cpp_src = """
torch::Tensor argmax_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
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