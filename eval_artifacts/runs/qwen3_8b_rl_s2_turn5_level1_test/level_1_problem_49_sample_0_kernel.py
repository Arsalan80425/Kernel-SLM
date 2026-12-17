import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Corrected CUDA code for max reduction along a specified dimension
source = """
#include <torch/extension.h>

__global__ void max_reduction_kernel(const float* input, float* output, int dim, const int64_t* sizes, const int64_t* strides, int64_t total_slices) {
    int slice_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (slice_idx >= total_slices) return;

    // Compute input and output indices
    int64_t input_idx = slice_idx * strides[dim];
    int64_t output_idx = slice_idx * strides[dim];

    // Compute max along the specified dimension
    float max_val = -INFINITY;
    for (int i = 0; i < sizes[dim]; ++i) {
        int64_t idx = input_idx + i * strides[dim];
        max_val = fmaxf(max_val, input[idx]);
    }

    output[output_idx] = max_val;
}

torch::Tensor max_reduction_cuda(torch::Tensor input, int dim) {
    // Get input sizes and strides
    auto sizes = input.sizes();
    auto strides = input.strides();

    // Calculate total slices and output size
    int64_t total_slices = 1;
    for (int i = 0; i < dim; ++i) total_slices *= sizes[i];
    for (int i = dim + 1; i < input.dim(); ++i) total_slices *= sizes[i];

    // Create output tensor
    auto output = torch::empty({total_slices}, input.options());

    // Launch kernel
    int64_t block_size = 256;
    int64_t grid_size = (total_slices + block_size - 1) / block_size;
    max_reduction_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.data_ptr<float>(),
        dim,
        sizes.data_ptr<int64_t>(),
        strides.data_ptr<int64_t>(),
        total_slices
    );

    return output;
}
"""

cpp_src = """
torch::Tensor max_reduction_cuda(torch::Tensor input, int dim);
"""

# Load the corrected CUDA extension
max_ext = load_inline(
    name='max_ext',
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
        return max_ext.max_reduction_cuda(x, self.dim)