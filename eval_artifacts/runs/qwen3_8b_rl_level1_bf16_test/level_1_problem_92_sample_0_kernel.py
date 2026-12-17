import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for exclusive cumulative sum
source = """
#include <torch/extension.h>

__global__ void exclusive_cumsum_kernel(const float* input, float* output, int64_t input_stride, int64_t input_size, int64_t dim_size, int64_t total_elements) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    int64_t pos = idx;
    int64_t output_idx = pos;

    // Compute exclusive cumulative sum
    float sum = 0.0f;
    for (int64_t i = 0; i < dim_size; ++i) {
        if (i == pos) {
            sum = 0.0f;
        } else {
            sum += input[input_stride * i];
        }
        output[output_idx] = sum;
        output_idx += input_size;
    }
}

torch::Tensor exclusive_cumsum_cuda(torch::Tensor input, int64_t dim) {
    TORCH_CHECK(input.dim() >= 1, "Input must have at least one dimension");
    TORCH_CHECK(dim < input.dim(), "Dimension out of bounds");

    int64_t input_size = input.size(dim);
    int64_t total_elements = input.numel();

    torch::Tensor output = torch::empty_like(input);

    int64_t input_stride = input.stride(dim);

    int64_t block_size = 256;
    int64_t grid_size = (total_elements + block_size - 1) / block_size;

    exclusive_cumsum_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input_stride,
        input_size,
        dim_size,
        total_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor exclusive_cumsum_cuda(torch::Tensor input, int64_t dim);
"""

# Load the CUDA extension
exclusive_cumsum = load_inline(
    name='exclusive_cumsum',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['exclusive_cumsum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return exclusive_cumsum.exclusive_cumsum_cuda(x, self.dim)