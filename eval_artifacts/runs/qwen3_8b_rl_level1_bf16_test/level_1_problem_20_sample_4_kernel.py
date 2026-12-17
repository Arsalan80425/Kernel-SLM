import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused leaky_relu
source = """
#include <torch/extension.h>

__global__ void leaky_relu_kernel(const float* x, float* out, float negative_slope, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = x[idx];
        out[idx] = (val > 0) ? val : val * negative_slope;
    }
}

torch::Tensor leaky_relu_cuda(torch::Tensor x, float negative_slope) {
    auto output = torch::empty_like(x);
    int num_elements = x.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    leaky_relu_kernel<<<grid_size, block_size>>>(x.data_ptr<float>(), output.data_ptr<float>(), negative_slope, num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor leaky_relu_cuda(torch::Tensor x, float negative_slope);
"""

# Load the CUDA extension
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