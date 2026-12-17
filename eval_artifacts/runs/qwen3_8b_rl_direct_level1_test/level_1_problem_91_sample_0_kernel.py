import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for reverse cumulative sum
source = """
#include <torch/extension.h>

__global__ void reverse_cumsum_kernel(const float* input, float* output, int size, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    int64_t* input_strides = (int64_t*)malloc(dim * sizeof(int64_t));
    int64_t* output_strides = (int64_t*)malloc(dim * sizeof(int64_t));
    int64_t* input_shape = (int64_t*)malloc(dim * sizeof(int64_t));
    int64_t* output_shape = (int64_t*)malloc(dim * sizeof(int64_t));

    // Compute strides and shapes
    int64_t stride = 1;
    for (int i = dim - 1; i >= 0; i--) {
        input_shape[i] = stride;
        input_strides[i] = stride;
        stride *= input_shape[i];
    }

    // Compute output strides and shapes
    stride = 1;
    for (int i = dim - 1; i >= 0; i--) {
        output_shape[i] = stride;
        output_strides[i] = stride;
        stride *= output_shape[i];
    }

    // Compute linear index in the cumulative dimension
    int64_t linear_idx = idx;
    int64_t cumulative_idx = linear_idx / input_shape[dim];
    int64_t remainder = linear_idx % input_shape[dim];

    // Compute the cumulative sum
    float sum = 0.0f;
    for (int i = remainder; i < input_shape[dim]; i++) {
        int64_t pos = cumulative_idx * input_shape[dim] + i;
        sum += input[pos];
    }

    // Write the result
    output[linear_idx] = sum;

    free(input_strides);
    free(output_strides);
    free(input_shape);
    free(output_shape);
}

torch::Tensor reverse_cumsum_cuda(torch::Tensor input, int dim) {
    auto output = torch::empty_like(input);
    int64_t size = input.numel();
    int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    reverse_cumsum_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), size, dim);
    return output;
}
"""

cpp_src = """
torch::Tensor reverse_cumsum_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
reverse_cumsum = load_inline(
    name='reverse_cumsum',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['reverse_cumsum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return reverse_cumsum.reverse_cumsum_cuda(x, self.dim)