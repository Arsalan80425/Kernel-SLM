import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused ReLU
source = """
#include <torch/extension.h>

__global__ void relu_kernel(const float* input, float* output, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = fmaxf(input[idx], 0.0f);
    }
}

torch::Tensor relu_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int64_t size = input.numel();
    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    relu_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), size);
    return output;
}
"""

cpp_src = """
torch::Tensor relu_cuda(torch::Tensor input);
"""

# Load the CUDA extension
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