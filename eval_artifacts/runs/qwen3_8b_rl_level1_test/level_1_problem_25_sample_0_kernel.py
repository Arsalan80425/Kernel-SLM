import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused Swish activation
source = """
#include <torch/extension.h>

__global__ void swish_kernel(const float* x, float* out, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        const float val = x[idx];
        out[idx] = val * (1.0f / (1.0f + expf(-val)));
    }
}

torch::Tensor swish_cuda(torch::Tensor x) {
    auto out = torch::empty_like(x);
    const int num_elements = x.numel();
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;
    swish_kernel<<<grid_size, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), num_elements);
    return out;
}
"""

cpp_src = """
torch::Tensor swish_cuda(torch::Tensor x);
"""

# Load the CUDA extension
swish_extension = load_inline(
    name='swish_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['swish_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return swish_extension.swish_cuda(x)