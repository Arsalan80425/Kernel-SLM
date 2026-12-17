import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused hardsigmoid CUDA kernel
source = """
#include <torch/extension.h>

__global__ void hardsigmoid_kernel(const float* input, float* output, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float x = input[idx];
        output[idx] = fmaxf(0.0f, fminf((x + 3.0f) / 6.0f, 1.0f));
    }
}

torch::Tensor hardsigmoid_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int64_t size = input.numel();
    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    hardsigmoid_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), size);
    return output;
}
"""

cpp_src = """
torch::Tensor hardsigmoid_cuda(torch::Tensor input);
"""

# Load the CUDA extension
hardsigmoid_ext = load_inline(
    name='hardsigmoid_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['hardsigmoid_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return hardsigmoid_ext.hardsigmoid_cuda(x)