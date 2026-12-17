import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused cumulative sum
source = """
#include <torch/extension.h>

__global__ void cumsum_kernel(const float* input, float* output, int dim, int size, int stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    int64_t input_idx = idx;
    int64_t output_idx = idx;

    for (int i = 0; i < dim; ++i) {
        input_idx /= stride;
        input_idx %= stride;
        output_idx /= stride;
        output_idx %= stride;
    }

    float sum = 0.0f;
    for (int i = 0; i <= dim; ++i) {
        sum += input[input_idx];
        output[output_idx] = sum;
        input_idx /= stride;
        input_idx %= stride;
        output_idx /= stride;
        output_idx %= stride;
    }
}

torch::Tensor cumsum_cuda(torch::Tensor input, int dim) {
    auto output = torch::empty_like(input);
    int size = input.numel();
    int stride = input.stride(dim);
    int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    cumsum_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), dim, size, stride);
    return output;
}
"""

cpp_src = """
torch::Tensor cumsum_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
cumsum_extension = load_inline(
    name='cumsum_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['cumsum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return cumsum_extension.cumsum_cuda(x, self.dim)