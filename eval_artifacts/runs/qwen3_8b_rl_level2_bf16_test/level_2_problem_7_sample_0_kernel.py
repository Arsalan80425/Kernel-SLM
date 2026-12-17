import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused activation functions and bias addition
source = """
#include <torch/extension.h>

__global__ void fused_activations_kernel(const float* input, const float* bias, float* output, int num_elements, int bias_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx];
        
        // ReLU
        val = fmaxf(val, 0.0f);
        
        // LeakyReLU with negative_slope=0.01
        val = (val > 0.0f) ? val : val * 0.01f;
        
        // GELU approximation
        const float gelu_coeff = 0.044715f;
        const float gelu_scale = 0.7978845608f;
        val = 0.5f * val * (1.0f + tanhf(gelu_scale * (val + gelu_coeff * val * val * val)));
        
        // Sigmoid
        val = 1.0f / (1.0f + expf(-val));
        
        // Add bias
        val += bias[idx % bias_size];
        
        output[idx] = val;
    }
}

torch::Tensor fused_activations_cuda(torch::Tensor input, torch::Tensor bias) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    int bias_size = bias.numel();
    
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    fused_activations_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements,
        bias_size
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_activations_cuda(torch::Tensor input, torch::Tensor bias);
"""

# Load the CUDA extension
fused_activations = load_inline(
    name='fused_activations',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_activations_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))  # Maintain original parameter name

    def forward(self, x):
        x = self.conv(x)
        return fused_activations.fused_activations_cuda(x, self.bias)