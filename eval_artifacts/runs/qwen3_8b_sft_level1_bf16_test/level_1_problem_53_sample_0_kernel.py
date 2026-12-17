import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for min reduction
source = """
#include <torch/extension.h>

__global__ void min_reduction_kernel(const float* input, float* output, int input_size, int dim_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= input_size) return;

    float min_val = INFINITY;
    for (int i = idx; i < input_size; i += blockDim.x * gridDim.x) {
        min_val = fminf(min_val, input[i]);
    }

    if (min_val != INFINITY) {
        output[idx / dim_size] = min_val;
    }
}

torch::Tensor min_reduction_cuda(torch::Tensor input, int dim) {
    int input_size = input.numel();
    int dim_size = input.size(dim);
    torch::Tensor output = torch::empty({input_size / dim_size}, input.options());

    int block_size = 256;
    int grid_size = (input_size + block_size - 1) / block_size;

    min_reduction_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), input_size, dim_size);

    return output;
}
"""

cpp_src = """
torch::Tensor min_reduction_cuda(torch::Tensor input, int dim);
"""

# Compile and load the CUDA extension
min_reduction = load_inline(
    name='min_reduction',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['min_reduction_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return min_reduction.min_reduction_cuda(x, self.dim)