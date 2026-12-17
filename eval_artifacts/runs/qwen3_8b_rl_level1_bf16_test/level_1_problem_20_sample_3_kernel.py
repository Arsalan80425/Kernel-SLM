import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused LeakyReLU CUDA kernel
source = """
#include <torch/extension.h>

__global__ void leaky_relu_kernel(const float* input, float* output, float negative_slope, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx];
        output[idx] = (val > 0.0f) ? val : val * negative_slope;
    }
}

torch::Tensor leaky_relu_cuda(torch::Tensor input, float negative_slope) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;
    
    leaky_relu_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        negative_slope,
        num_elements
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor leaky_relu_cuda(torch::Tensor input, float negative_slope);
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