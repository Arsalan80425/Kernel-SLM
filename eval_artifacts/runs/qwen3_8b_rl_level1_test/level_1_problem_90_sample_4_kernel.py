import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused cumprod
source = """
#include <torch/extension.h>

__global__ void cumprod_kernel(const float* input, float* output, int batch_size, int num_elements) {
    int row = blockIdx.x;
    if (row >= batch_size) return;

    const float* row_input = input + row * num_elements;
    float* row_output = output + row * num_elements;

    float product = 1.0f;
    for (int i = 0; i < num_elements; ++i) {
        product *= row_input[i];
        row_output[i] = product;
    }
}

torch::Tensor cumprod_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(dim == 1, "Cumprod only supported along dim=1");
    auto sizes = input.sizes();
    int batch_size = sizes[0];
    int num_elements = sizes.size() > 1 ? sizes[1] : 1;

    auto output = torch::empty_like(input);
    const int block_size = 256;
    const int grid_size = batch_size;

    cumprod_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        num_elements
    );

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