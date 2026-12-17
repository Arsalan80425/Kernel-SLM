import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for Softsign activation
source = """
#include <torch/extension.h>

__global__ void softsign_kernel(const float* input, float* output, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float x = input[idx];
        output[idx] = x / (1.0f + fabsf(x));
    }
}

torch::Tensor softsign_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int64_t size = input.numel();
    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    softsign_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), size);
    return output;
}
"""

cpp_src = """
torch::Tensor softsign_cuda(torch::Tensor input);
"""

# Compile and load the CUDA extension
softsign_extension = load_inline(
    name='softsign_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['softsign_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return softsign_extension.softsign_cuda(x)