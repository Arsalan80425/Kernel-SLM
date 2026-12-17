import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for max reduction along a specified dimension
source = """
#include <torch/extension.h>

__global__ void max_reduction_kernel(const float* input, float* output, int dim, int input_size, int reduction_size) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= input_size) return;

    int64_t start = index * reduction_size;
    float max_val = -INFINITY;

    for (int i = 0; i < reduction_size; ++i) {
        int64_t input_idx = start + i;
        max_val = fmaxf(max_val, input[input_idx]);
    }

    output[index] = max_val;
}

torch::Tensor max_reduction_cuda(torch::Tensor input, int dim) {
    auto sizes = input.sizes();
    int64_t input_size = input.numel();
    int64_t reduction_size = input.size(dim);
    std::vector<int64_t> output_sizes(sizes.begin(), sizes.end());
    output_sizes.erase(output_sizes.begin() + dim);
    auto output = torch::empty(output_sizes, input.options());

    int64_t total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    max_reduction_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.data_ptr<float>(),
        dim,
        input_size,
        reduction_size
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