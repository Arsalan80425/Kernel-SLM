import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused activation and bias addition
source = """
#include <torch/extension.h>

__global__ void fused_activation_bias_kernel(
    const float* input,
    const float* bias,
    float* output,
    int num_elements,
    int out_channels,
    int spatial_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    // Calculate output channel index
    int oc = idx % out_channels;
    int spatial_idx = idx / out_channels;
    int spatial_dim = spatial_size;

    // Apply ReLU
    float val = fmaxf(0.0f, input[idx]);

    // Apply LeakyReLU with negative_slope=0.01
    val = val > 0.0f ? val : 0.01f * val;

    // Apply GELU approximation (tanh version)
    float gelu = val * 0.5f * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));

    // Apply Sigmoid
    gelu = 1.0f / (1.0f + expf(-gelu));

    // Add bias
    output[idx] = gelu + bias[oc];
}

torch::Tensor fused_activation_bias_cuda(torch::Tensor input, torch::Tensor bias) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    int out_channels = bias.size(0);
    int spatial_size = input.size(2) * input.size(3) * input.size(4);

    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_activation_bias_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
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
torch::Tensor fused_activation_bias_cuda(torch::Tensor input, torch::Tensor bias);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_activation_bias_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = self.conv(x)
        return fused_ops.fused_activation_bias_cuda(x, self.bias)