import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused activation functions and bias addition
source = """
#include <torch/extension.h>

__global__ void fused_activations_bias_kernel(const float* input, float* output, const float* bias, 
                                             int N, int C, int D, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * D * H * W) return;

    int n = idx / (C * D * H * W);
    int c = (idx / (D * H * W)) % C;
    int d = (idx / (H * W)) % D;
    int h = (idx / W) % H;
    int w = idx % W;

    float val = input[idx];
    val = fmaxf(0.0f, val); // ReLU
    val = fmaxf(val * 0.01f, val); // LeakyReLU
    val = val * 0.5f * (1.0f + tanhf(0.7978845608f * (val + 0.5f))); // GELU
    val = 1.0f / (1.0f + expf(-val)); // Sigmoid
    val += bias[c]; // Add bias
    output[idx] = val;
}

torch::Tensor fused_activations_bias_cuda(torch::Tensor input, torch::Tensor bias) {
    auto output = torch::empty_like(input);
    int64_t num_elements = input.numel();
    int64_t block_size = 256;
    int64_t grid_size = (num_elements + block_size - 1) / block_size;
    
    fused_activations_bias_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        bias.data_ptr<float>(),
        input.size(0),
        input.size(1),
        input.size(2),
        input.size(3),
        input.size(4)
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_activations_bias_cuda(torch::Tensor input, torch::Tensor bias);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_activations_bias_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))  # Maintain original parameter name

    def forward(self, x):
        x = self.conv(x)
        x = fused_ops.fused_activations_bias_cuda(x, self.bias)
        return x