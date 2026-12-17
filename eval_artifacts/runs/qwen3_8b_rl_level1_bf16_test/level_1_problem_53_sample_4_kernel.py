import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for min reduction along a specified dimension
source = """
#include <torch/extension.h>

__global__ void min_reduction_kernel(const float* input, float* output, int input_size, int output_size, int reduction_dim_size) {
    int output_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (output_idx >= output_size) return;

    float min_val = INFINITY;
    for (int i = 0; i < reduction_dim_size; ++i) {
        int input_idx = output_idx * reduction_dim_size + i;
        min_val = fminf(min_val, input[input_idx]);
    }
    output[output_idx] = min_val;
}

torch::Tensor min_reduction_cuda(torch::Tensor input, int dim) {
    auto sizes = input.sizes().vec();
    sizes.erase(sizes.begin() + dim);
    auto strides = input.strides().vec();
    strides.erase(strides.begin() + dim);

    int input_size = input.numel();
    int output_size = 1;
    for (auto size : sizes) output_size *= size;
    int reduction_dim_size = 1;
    for (auto size : input.sizes().vec()) {
        if (std::find(sizes.begin(), sizes.end(), size) == sizes.end()) {
            reduction_dim_size = size;
            break;
        }
    }

    torch::Tensor output = torch::empty({output_size}, input.options());
    int block_size = 256;
    int grid_size = (output_size + block_size - 1) / block_size;

    min_reduction_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input_size,
        output_size,
        reduction_dim_size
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