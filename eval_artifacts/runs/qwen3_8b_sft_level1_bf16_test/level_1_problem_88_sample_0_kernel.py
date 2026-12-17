import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GELU computation
source = """
#include <torch/extension.h>
#include <math.h>

__global__ void fused_gelu_kernel(const float* input, float* output, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        const float x = input[idx];
        const float x_cubed = x * x * x;
        const float term = 0.044715f * x_cubed;
        const float inside = x + term;
        const float tanh_arg = 0.7978845608f * inside;
        const float tanh_val = tanhf(tanh_arg);
        output[idx] = 0.5f * x * (1.0f + tanh_val);
    }
}

torch::Tensor fused_gelu_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    const int64_t size = input.numel();
    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;
    fused_gelu_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), size);
    return output;
}
"""

cpp_src = """
torch::Tensor fused_gelu_cuda(torch::Tensor input);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gelu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x):
        return fused_ops.fused_gelu_cuda(x)