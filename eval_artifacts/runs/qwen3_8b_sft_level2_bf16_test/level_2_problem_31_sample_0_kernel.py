import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_kernel(const float* input, float* output, const float* bias, float scaling_factor, 
                             int out_channels, int height, int width, int total_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    // Calculate 4D indices
    int b = idx / (out_channels * height * width);
    int rem = idx % (out_channels * height * width);
    int c = rem / (height * width);
    rem %= (height * width);
    int h = rem / width;
    int w = rem % width;

    // Compute all operations in sequence
    float val = input[idx];
    float min_val = fminf(val, scaling_factor);  // Combine min with scaling
    float result = (min_val + bias[c]) * scaling_factor;

    output[idx] = result;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, float scaling_factor) {
    auto output = torch::empty_like(input);
    int total_elements = input.numel();
    
    int out_channels = input.size(1);
    int height = input.size(2);
    int width = input.size(3);
    
    const int block_size = 256;
    int num_blocks = (total_elements + block_size - 1) / block_size;
    
    fused_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        bias.data_ptr<float>(),
        scaling_factor,
        out_channels,
        height,
        width,
        total_elements
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, float scaling_factor);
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
    def __init__(self, in_channels, out_channels, kernel_size, constant_value, bias_shape, scaling_factor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.constant_value = constant_value
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = self.conv(x)
        return fused_ops.fused_ops_cuda(x, self.bias, self.scaling_factor)