import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GELU activation
source = """
#include <torch/extension.h>
#include <math.h>

__global__ void fused_gelu_kernel(const float* input, float* output, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        float x3 = x * x * x;
        float term = x + 0.044715f * x3;
        float tanh_arg = sqrtf(2.0f / M_PI) * term;
        output[idx] = 0.5f * x * (1.0f + tanhf(tanh_arg));
    }
}

torch::Tensor fused_gelu_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_gelu_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor fused_gelu_cuda(torch::Tensor input);
"""

# Compile and load the CUDA extension
fused_gelu = load_inline(
    name='fused_gelu',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gelu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return fused_gelu.fused_gelu_cuda(x)