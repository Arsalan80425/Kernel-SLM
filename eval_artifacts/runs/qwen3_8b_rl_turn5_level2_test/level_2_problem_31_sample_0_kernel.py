import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused min, add, and multiply operations with correct bias indexing
source = """
#include <torch/extension.h>

__global__ void fused_min_add_mul_kernel(
    const float* input,
    const float* bias,
    float constant,
    float scaling_factor,
    float* output,
    int num_elements,
    int H,
    int W,
    int C
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        // Calculate channel index based on input dimensions
        int channel = (idx / (H * W)) % C;
        float val = fminf(input[idx], constant);
        val += bias[channel];
        val *= scaling_factor;
        output[idx] = val;
    }
}

torch::Tensor fused_min_add_mul_cuda(
    torch::Tensor input,
    torch::Tensor bias,
    float constant,
    float scaling_factor
) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    int H = input.size(2);
    int W = input.size(3);
    int C = input.size(1);
    
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    fused_min_add_mul_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        constant,
        scaling_factor,
        output.data_ptr<float>(),
        num_elements,
        H,
        W,
        C
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_min_add_mul_cuda(torch::Tensor input, torch::Tensor bias, float constant, float scaling_factor);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_min_add_mul_cuda'],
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
        return fused_ops.fused_min_add_mul_cuda(x, self.bias, self.constant_value, self.scaling_factor)