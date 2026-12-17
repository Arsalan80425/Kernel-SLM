import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused min reduction
source = """
#include <torch/extension.h>

__global__ void min_reduction_kernel(const float* input, float* output, int dim_size, int total_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    float min_val = INFINITY;
    for (int i = 0; i < dim_size; ++i) {
        int input_idx = idx + i * total_elements;
        min_val = fminf(min_val, input[input_idx]);
    }
    output[idx] = min_val;
}

torch::Tensor min_reduction_cuda(torch::Tensor input, int dim) {
    int total_elements = input.numel() / input.size(dim);
    torch::Tensor output = torch::empty(total_elements, input.options());

    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    min_reduction_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input.size(dim),
        total_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor min_reduction_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
min_reduction = load_inline(
    name='min_reduction',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['min_reduction_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return min_reduction.min_reduction_cuda(x, self.dim)