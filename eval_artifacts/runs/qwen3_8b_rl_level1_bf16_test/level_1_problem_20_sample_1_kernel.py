import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for LeakyReLU
source = """
#include <torch/extension.h>

__global__ void leaky_relu_kernel(const float* x, float* y, float negative_slope, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        y[idx] = (x[idx] > 0.0f) ? x[idx] : x[idx] * negative_slope;
    }
}

torch::Tensor leaky_relu_cuda(torch::Tensor x, float negative_slope) {
    auto y = torch::empty_like(x);
    int64_t size = x.numel();
    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    leaky_relu_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), y.data_ptr<float>(), negative_slope, size);
    return y;
}
"""

cpp_src = """
torch::Tensor leaky_relu_cuda(torch::Tensor x, float negative_slope);
"""

# Compile and load the CUDA extension
leaky_relu_ext = load_inline(
    name='leaky_relu_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['leaky_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, negative_slope: float = 0.01):
        super().__init__()
        self.negative_slope = negative_slope

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return leaky_relu_ext.leaky_relu_cuda(x, self.negative_slope)