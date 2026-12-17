import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused GELU CUDA kernel
source = """
#include <torch/extension.h>

__global__ void gelu_kernel(const float* input, float* output, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        float x3 = x * x * x;
        float term = 0.044715f * x3;
        float tanh_arg = x + term;
        tanh_arg *= sqrtf(2.0f / M_PI);
        float tanh_val = tanhf(tanh_arg);
        output[idx] = 0.5f * x * (1.0f + tanh_val);
    }
}

torch::Tensor gelu_cuda(torch::Tensor input) {
    torch::Tensor output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    gelu_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor gelu_cuda(torch::Tensor input);
"""

# Compile and load the CUDA extension
gelu_ext = load_inline(
    name='gelu_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gelu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return gelu_ext.gelu_cuda(x)