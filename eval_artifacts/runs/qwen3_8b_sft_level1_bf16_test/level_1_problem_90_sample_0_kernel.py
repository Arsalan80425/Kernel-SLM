import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused cumulative product
source = """
#include <torch/extension.h>

__global__ void cumprod_kernel(const float* input, float* output, int num_elements, int dim_size, const int* strides) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    int* indices = new int[output.dim()];
    int* input_indices = new int[output.dim()];

    // Convert linear index to N-dimensional indices
    for (int i = 0; i < output.dim(); ++i) {
        indices[i] = idx / strides[i];
        idx %= strides[i];
    }

    // Compute the cumulative product
    float product = 1.0f;
    for (int i = 0; i < dim_size; ++i) {
        int input_idx = 0;
        for (int d = 0; d < output.dim(); ++d) {
            input_idx += indices[d] * strides[d];
        }
        product *= input[input_idx];
        output[input_idx] = product;
    }

    delete[] indices;
    delete[] input_indices;
}

torch::Tensor cumprod_cuda(torch::Tensor input, int dim) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    int dim_size = input.size(dim);
    auto strides = input.strides().vec();

    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    cumprod_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements,
        dim_size,
        strides.data()
    );

    return output;
}
"""

cpp_src = """
torch::Tensor cumprod_cuda(torch::Tensor input, int dim);
"""

# Compile and load the CUDA extension
cumprod_extension = load_inline(
    name='cumprod_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['cumprod_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return cumprod_extension.cumprod_cuda(x, self.dim)