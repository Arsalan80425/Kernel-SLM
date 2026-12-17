import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused scaling, tanh, bias, and sigmoid
source = """
#include <torch/extension.h>

__global__ void fused_activation_kernel(const float* input, const float* scaling, const float* bias, float* output, 
                                       int num_elements, int out_channels, int spatial_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    int c = (idx / spatial_size) % out_channels;
    float val = input[idx] * scaling[c];
    val = tanhf(val);
    output[idx] = 1.0f / (1.0f + expf(-val * bias[c]));
}

torch::Tensor fused_activation_cuda(torch::Tensor input, torch::Tensor scaling, torch::Tensor bias) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    int out_channels = scaling.size(0);
    int spatial_size = input.size(1) * input.size(2) * input.size(3);

    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_activation_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        scaling.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements,
        out_channels,
        spatial_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_activation_cuda(torch::Tensor input, torch::Tensor scaling, torch::Tensor bias);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_activation_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor, bias_shape):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.scaling_factor = nn.Parameter(torch.randn(bias_shape))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = self.conv(x)
        return fused_ops.fused_activation_cuda(x, self.scaling_factor, self.bias)