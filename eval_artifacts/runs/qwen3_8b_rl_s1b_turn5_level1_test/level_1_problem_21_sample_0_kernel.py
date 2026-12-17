import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Optimized CUDA kernel for fused sigmoid activation
source = """
#include <torch/extension.h>

__global__ void sigmoid_kernel(const float* input, float* output, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        output[idx] = 1.0f / (1.0f + expf(-x));
    }
}

torch::Tensor sigmoid_cuda(torch::Tensor input) {
    auto input_contig = input.contiguous();
    auto output = torch::empty_like(input_contig);
    int num_elements = input_contig.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    sigmoid_kernel<<<grid_size, block_size>>>(input_contig.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor sigmoid_cuda(torch::Tensor input);
"""

# Load the optimized CUDA extension
sigmoid_extension = load_inline(
    name='sigmoid_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['sigmoid_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return sigmoid_extension.sigmoid_cuda(x)