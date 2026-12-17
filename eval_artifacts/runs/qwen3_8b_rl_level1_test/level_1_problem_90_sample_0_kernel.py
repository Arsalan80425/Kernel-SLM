import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused cumulative product
source = """
#include <torch/extension.h>

__global__ void cumprod_kernel(const float* input, float* output, int dim_size, int total_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    const float* input_ptr = input + idx;
    float* output_ptr = output + idx;

    float product = 1.0f;
    for (int i = 0; i < dim_size; ++i) {
        product *= input_ptr[i * total_elements];
        output_ptr[i * total_elements] = product;
    }
}

torch::Tensor cumprod_cuda(torch::Tensor input, int dim) {
    auto output = torch::empty_like(input);
    int total_elements = input.numel();
    int dim_size = input.size(dim);

    const int block_size = 256;
    int num_blocks = (total_elements + block_size - 1) / block_size;

    cumprod_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), dim_size, total_elements);

    return output;
}
"""

cpp_src = """
torch::Tensor cumprod_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
fused_cumprod = load_inline(
    name='fused_cumprod',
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
        return fused_cumprod.cumprod_cuda(x, self.dim)