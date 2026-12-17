import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused argmin operation
source = """
#include <torch/extension.h>

__global__ void argmin_kernel(const float* input, int* output, int dim_size, int total_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    int64_t* indices = reinterpret_cast<int64_t*>(output);
    int64_t min_val = INFINITY;
    int64_t min_idx = -1;

    for (int i = 0; i < dim_size; ++i) {
        int64_t input_idx = idx * dim_size + i;
        float val = input[input_idx];
        if (val < min_val) {
            min_val = val;
            min_idx = i;
        }
    }

    indices[idx] = min_idx;
}

torch::Tensor argmin_cuda(torch::Tensor input, int dim) {
    int64_t total_elements = input.size(dim);
    int64_t dim_size = input.stride(dim);
    int64_t num_elements = input.numel() / dim_size;

    torch::Tensor output = torch::empty({num_elements}, input.options().dtype(torch::kInt64));
    int64_t total_elements_cuda = total_elements;

    const int block_size = 256;
    int num_blocks = (total_elements_cuda + block_size - 1) / block_size;

    argmin_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<int64_t>(), dim_size, num_elements);

    return output;
}
"""

cpp_src = """
torch::Tensor argmin_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
argmin_extension = load_inline(
    name='argmin_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['argmin_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return argmin_extension.argmin_cuda(x, self.dim)