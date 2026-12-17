import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused mean reduction
source = """
#include <torch/extension.h>

__global__ void mean_reduction_kernel(const float* input, float* output, int dim_size, int total_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    float sum = 0.0f;
    for (int i = 0; i < dim_size; ++i) {
        int input_idx = idx + i * total_elements;
        sum += input[input_idx];
    }

    output[idx] = sum / dim_size;
}

torch::Tensor mean_reduction_cuda(torch::Tensor input, int dim) {
    int total_elements = input.numel() / input.size(dim);
    int dim_size = input.size(dim);

    torch::Tensor output = torch::empty({total_elements}, input.options());
    int num_blocks = (total_elements + 255) / 256;

    mean_reduction_kernel<<<num_blocks, 256>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        dim_size,
        total_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor mean_reduction_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
mean_reduction = load_inline(
    name='mean_reduction',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['mean_reduction_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return mean_reduction.mean_reduction_cuda(x, self.dim)