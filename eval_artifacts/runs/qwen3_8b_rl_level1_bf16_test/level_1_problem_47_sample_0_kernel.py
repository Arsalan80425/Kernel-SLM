import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for sum reduction along a specified dimension
source = """
#include <torch/extension.h>

__global__ void sum_reduce_kernel(const float* input, float* output, 
                                  int input_dim, int output_dim, 
                                  int stride_dim, int total_output_elements) {
    int output_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (output_idx >= total_output_elements) return;

    // Calculate input indices
    int input_idx = output_idx * stride_dim;
    output[output_idx] = input[input_idx];
}

torch::Tensor sum_reduce_cuda(torch::Tensor input, int dim) {
    // Get input dimensions
    int64_t input_size = input.numel();
    std::vector<int64_t> input_shape = input.sizes().vec();
    int64_t output_size = 1;
    
    // Calculate output dimensions
    for (int i = 0; i < input_shape.size(); ++i) {
        if (i != dim) {
            output_size *= input_shape[i];
        }
    }
    
    // Create output tensor with keepdim=True
    auto output = torch::empty({output_size}, input.options());
    int64_t total_output_elements = output.numel();
    
    // Calculate stride values
    int stride_dim = input.stride(dim);
    int64_t input_dim = input.size(dim);
    
    // Launch kernel
    const int block_size = 256;
    int grid_size = (total_output_elements + block_size - 1) / block_size;
    
    sum_reduce_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input_dim,
        output_dim,
        stride_dim,
        total_output_elements
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor sum_reduce_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
sum_reduce = load_inline(
    name='sum_reduce',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['sum_reduce_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return sum_reduce.sum_reduce_cuda(x, self.dim)