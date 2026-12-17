import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused activation and bias addition CUDA kernel
source = """
#include <torch/extension.h>

__global__ void fused_activations_bias_kernel(
    const float* input,
    float* output,
    const float* bias,
    int num_elements,
    int out_channels,
    int spatial_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    // Calculate output channel and spatial indices
    int c = (idx / spatial_size) % out_channels;
    int spatial_idx = idx % spatial_size;
    int spatial_dim = spatial_size / out_channels;
    int d = spatial_idx / spatial_dim;
    int h = (spatial_idx % spatial_dim) / spatial_dim;
    int w = spatial_idx % spatial_dim;

    // Compute activations sequentially
    float val = input[idx];
    val = fmaxf(val, 0.0f);  // ReLU
    val = val > 0 ? val : 0.01f * val;  // LeakyReLU
    val = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));
    val = 1.0f / (1.0f + expf(-val));  // Sigmoid
    val += bias[c];

    output[idx] = val;
}

torch::Tensor fused_activations_bias_cuda(torch::Tensor input, torch::Tensor bias) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    int out_channels = bias.size(0);
    int spatial_size = input.size(2) * input.size(3) * input.size(4);

    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_activations_bias_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        bias.data_ptr<float>(),
        num_elements,
        out_channels,
        spatial_size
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
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = self.conv(x)
        return fused_ops.fused_activations_bias_cuda(x, self.bias)