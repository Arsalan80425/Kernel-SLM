import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused min, add, and multiply operations
source = """
#include <torch/extension.h>

__global__ void fused_kernel(const float* input, const float* bias, float scaling_factor, float constant_value, float* output, int num_elements, int bias_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx];
        val = fminf(val, constant_value);
        val += bias[idx % bias_size];
        val *= scaling_factor;
        output[idx] = val;
    }
}

torch::Tensor fused_conv_min_add_mul_cuda(torch::Tensor input, torch::Tensor bias, float scaling_factor, float constant_value) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    int bias_size = bias.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), bias.data_ptr<float>(), scaling_factor, constant_value, output.data_ptr<float>(), num_elements, bias_size);
    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_min_add_mul_cuda(torch::Tensor input, torch::Tensor bias, float scaling_factor, float constant_value);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_min_add_mul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, constant_value, bias_shape, scaling_factor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.constant_value = constant_value
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_conv_min_add_mul_cuda(self.conv(x), self.bias, self.scaling_factor, self.constant_value)