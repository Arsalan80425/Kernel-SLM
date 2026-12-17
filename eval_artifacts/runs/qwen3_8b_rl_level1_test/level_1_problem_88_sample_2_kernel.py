import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GELU computation
source = """
#include <torch/extension.h>
#include <math.h>

__global__ void gelu_kernel(const float* input, float* output, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        const float x = input[idx];
        const float cube = x * x * x;
        const float term = 0.044715f * cube;
        const float tanh_arg = x + term;
        const float tanh_val = tanhf(0.7978845608f * tanh_arg);
        output[idx] = 0.5f * x * (1.0f + tanh_val);
    }
}

torch::Tensor gelu_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    const int num_elements = input.numel();
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;
    gelu_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor gelu_cuda(torch::Tensor input);
"""

# Compile and load the CUDA extension
gelu_extension = load_inline(
    name='gelu_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gelu_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return gelu_extension.gelu_cuda(x)