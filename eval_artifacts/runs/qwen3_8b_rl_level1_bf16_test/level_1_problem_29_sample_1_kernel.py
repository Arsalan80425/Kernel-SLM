import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused Softplus
source = """
#include <torch/extension.h>
#include <math.h>

__global__ void softplus_kernel(const float* input, float* output, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        float sp = log1pf(expf(x));
        output[idx] = sp;
    }
}

torch::Tensor softplus_cuda(torch::Tensor input) {
    torch::Tensor output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    softplus_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor softplus_cuda(torch::Tensor input);
"""

# Compile and load the CUDA extension
softplus_extension = load_inline(
    name='softplus_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['softplus_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return softplus_extension.softplus_cuda(x)