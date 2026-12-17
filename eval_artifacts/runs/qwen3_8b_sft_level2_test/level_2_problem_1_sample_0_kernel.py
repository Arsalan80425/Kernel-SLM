import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused ReLU and bias addition
source = """
#include <torch/extension.h>

__global__ void fused_relu_add_bias_kernel(const float* input, const float* bias, float* output, int num_elements, int bias_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx];
        val = fmaxf(val, 0.0f);
        output[idx] = val + bias[idx % bias_size];
    }
}

torch::Tensor fused_relu_add_bias_cuda(torch::Tensor input, torch::Tensor bias) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    int bias_size = bias.size(0);
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_relu_add_bias_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), bias.data_ptr<float>(), output.data_ptr<float>(), num_elements, bias_size);
    return output;
}
"""

cpp_src = """
torch::Tensor fused_relu_add_bias_cuda(torch::Tensor input, torch::Tensor bias);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_relu_add_bias_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = self.conv(x)
        x = fused_ops.fused_relu_add_bias_cuda(x, self.bias)
        return x