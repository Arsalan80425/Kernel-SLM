import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused GELU CUDA kernel
source = """
#include <torch/extension.h>
#include <math.h>

__global__ void fused_gelu_kernel(const float* input, float* output, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        const float x = input[idx];
        const float x_cubed = x * x * x;
        const float tanh_arg = fmaf(x * 0.044715f, x_cubed, 0.0f) * 0.08849f;
        const float tanh_val = tanhf(tanh_arg);
        output[idx] = 0.5f * x * (1.0f + tanh_val);
    }
}

torch::Tensor fused_gelu_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    const int num_elements = input.numel();
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;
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