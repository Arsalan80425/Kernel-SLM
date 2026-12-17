import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_gelu_add_min_kernel(const float* input, const float* weight, const float* bias, float add_val, float min_val, float mul_val, float* output, int num_elements, int spatial_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx] + add_val;
        val = fminf(val, min_val);
        val = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));
        val *= mul_val;
        output[idx] = val;
    }
}

torch::Tensor fused_gelu_add_min_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float add_val, float min_val, float mul_val) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    int spatial_dim = input.size(2) * input.size(3);
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_gelu_add_min_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        add_val,
        min_val,
        mul_val,
        output.data_ptr<float>(),
        num_elements,
        spatial_dim
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_gelu_add_min_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float add_val, float min_val, float mul_val);
"""

# Compile and load CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gelu_add_min_cuda'],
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
        return fused_ops.fused_gelu_add_min_cuda(x, self.conv_transpose.weight, self.conv_transpose.bias, self.add_value, 0.0, self.multiply_value)