import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused cumulative sum
source = """
#include <torch/extension.h>

__global__ void cumsum_kernel(const float* input, float* output, int64_t size, int64_t stride, int64_t dim_size) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    int64_t offset = idx / dim_size;
    int64_t remainder = idx % dim_size;

    float sum = 0.0f;
    for (int64_t i = remainder; i < dim_size; i += blockDim.x * gridDim.x) {
        sum += input[offset * stride + i];
    }

    output[idx] = sum;
}

torch::Tensor cumsum_cuda(torch::Tensor input, int64_t dim) {
    auto sizes = input.sizes();
    int64_t dim_size = sizes[dim];
    int64_t size = input.numel();

    auto output = torch::empty_like(input);
    int64_t stride = input.stride(dim);

    const int block_size = 256;
    int64_t grid_size = (size + block_size - 1) / block_size;

    cumsum_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), size, stride, dim_size);

    return output;
}
"""

cpp_src = """
torch::Tensor cumsum_cuda(torch::Tensor input, int64_t dim);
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