import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused softmax CUDA kernel
source = """
#include <torch/extension.h>

__global__ void softmax_kernel(const float* input, float* output, int dim_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dim_size) return;

    float max_val = -INFINITY;
    for (int i = idx; i < dim_size; i += blockDim.x * gridDim.x) {
        max_val = fmaxf(max_val, input[i]);
    }

    float sum = 0.0f;
    for (int i = idx; i < dim_size; i += blockDim.x * gridDim.x) {
        sum += expf(input[i] - max_val);
    }

    for (int i = idx; i < dim_size; i += blockDim.x * gridDim.x) {
        output[i] = expf(input[i] - max_val) / sum;
    }
}

torch::Tensor softmax_cuda(torch::Tensor input) {
    int dim_size = input.size(1);
    torch::Tensor output = torch::empty_like(input);
    int block_size = 256;
    int grid_size = (dim_size + block_size - 1) / block_size;
    softmax_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), dim_size);
    return output;
}
"""

cpp_src = """
torch::Tensor softmax_cuda(torch::Tensor input);
"""

# Load the CUDA extension
softmax_extension = load_inline(
    name='softmax_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return softmax_extension.softmax_cuda(x)