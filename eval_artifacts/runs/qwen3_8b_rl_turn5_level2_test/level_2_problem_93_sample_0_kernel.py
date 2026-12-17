import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused operations
source = """
#include <torch/extension.h>
#include <math.h>

__global__ void fused_ops_kernel(float* data, float add_value, float multiply_value, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = data[idx];
        val += add_value;
        val = fminf(val, 0.0f);
        const float sqrt_2_over_pi = 0.7978845608f;
        const float cubic_coeff = 0.044715f;
        val = 0.5f * val * (1.0f + tanhf(sqrt_2_over_pi * (val + cubic_coeff * val * val * val)));
        val *= multiply_value;
        data[idx] = val;
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor x, float add_value, float multiply_value) {
    int num_elements = x.numel();
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;
    fused_ops_kernel<<<grid_size, block_size>>>(x.data_ptr<float>(), add_value, multiply_value, num_elements);
    return x;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor x, float add_value, float multiply_value);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, add_value, multiply_value):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride)
        self.add_value = add_value
        self.multiply_value = multiply_value

    def forward(self, x):
        x = self.conv_transpose(x)
        x = fused_ops.fused_ops_cuda(x, self.add_value, self.multiply_value)
        return x