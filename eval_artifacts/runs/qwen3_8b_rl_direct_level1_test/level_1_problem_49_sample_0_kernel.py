import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused max reduction
source = """
#include <torch/extension.h>

__global__ void max_reduction_kernel(const float* input, float* output, int dim_size, int total_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    float max_val = -INFINITY;
    for (int i = 0; i < dim_size; ++i) {
        int input_idx = idx + i * total_elements;
        max_val = fmaxf(max_val, input[input_idx]);
    }
    output[idx] = max_val;
}

torch::Tensor max_reduction_cuda(torch::Tensor input, int dim) {
    int total_elements = input.numel() / input.size(dim);
    torch::Tensor output = torch::empty(total_elements, input.options());

    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    max_reduction_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input.size(dim),
        total_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor max_reduction_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
max_reduction = load_inline(
    name='max_reduction',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['max_reduction_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return max_reduction.max_reduction_cuda(x, self.dim)