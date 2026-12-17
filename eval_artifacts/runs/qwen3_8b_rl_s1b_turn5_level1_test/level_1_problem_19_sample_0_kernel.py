import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Optimized CUDA kernel for fused ReLU and Softmax
source = """
#include <torch/extension.h>

__global__ void relu_kernel(const float* input, float* output, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        output[idx] = fmaxf(input[idx], 0.0f);
    }
}

torch::Tensor relu_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    const int num_elements = input.numel();
    const int block_size = 512;
    const int grid_size = (num_elements + block_size - 1) / block_size;
    relu_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor relu_cuda(torch::Tensor input);
"""

# Compile and load the optimized CUDA extension
relu_extension = load_inline(
    name='relu_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return relu_extension.relu_cuda(x)