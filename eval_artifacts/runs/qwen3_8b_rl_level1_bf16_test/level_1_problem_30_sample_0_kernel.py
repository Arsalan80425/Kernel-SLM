import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Softsign activation
source = """
#include <torch/extension.h>

__global__ void softsign_kernel(const float* input, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx];
        float abs_val = fabsf(val);
        output[idx] = val / (1.0f + abs_val);
    }
}

torch::Tensor softsign_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    softsign_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor softsign_cuda(torch::Tensor input);
"""

# Compile and load the CUDA extension
softsign_ext = load_inline(
    name='softsign_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['softsign_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return softsign_ext.softsign_cuda(x)