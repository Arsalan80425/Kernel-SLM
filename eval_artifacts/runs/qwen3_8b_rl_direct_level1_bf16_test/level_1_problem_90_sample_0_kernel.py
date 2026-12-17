import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused cumulative product
source = """
#include <torch/extension.h>

__global__ void cumprod_kernel(const float* input, float* output, int N, int dim_size, int stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    int* indices = new int[dim_size];
    int current_idx = idx;
    for (int i = 0; i < dim_size; ++i) {
        indices[i] = current_idx % stride;
        current_idx /= stride;
    }

    float product = 1.0f;
    for (int i = 0; i < dim_size; ++i) {
        product *= input[indices[i]];
        output[indices[i]] = product;
    }

    delete[] indices;
}

torch::Tensor cumprod_cuda(torch::Tensor input, int dim) {
    auto output = torch::empty_like(input);
    int N = input.size(dim);
    int dim_size = input.stride(dim);
    int stride = input.stride(dim);

    int block_size = 256;
    int grid_size = (N + block_size - 1) / block_size;

    cumprod_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N,
        dim_size,
        stride
    );

    return output;
}
"""

cpp_src = """
torch::Tensor cumprod_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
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