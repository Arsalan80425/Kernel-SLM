import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused conv + scaling + tanh + bias + sigmoid
source = """
#include <torch/extension.h>

__global__ void fused_activation_kernel(
    const float* input,
    const float* scaling,
    const float* bias,
    float* output,
    int batch_size,
    int channels,
    int depth_out,
    int height_out,
    int width_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * channels * depth_out * height_out * width_out;
    if (idx >= total_elements) return;

    // Calculate 5D indices
    int n = idx / (channels * depth_out * height_out * width_out);
    int c = (idx / (depth_out * height_out * width_out)) % channels;
    int d = (idx / (height_out * width_out)) % depth_out;
    int h = (idx / width_out) % height_out;
    int w = idx % width_out;

    float val = input[idx];
    val *= scaling[c];
    val = tanhf(val);
    val *= bias[c];
    val = 1.0f / (1.0f + expf(-val));
    output[idx] = val;
}

torch::Tensor fused_activation_cuda(
    torch::Tensor input,
    torch::Tensor scaling,
    torch::Tensor bias
) {
    auto output = torch::empty_like(input);
    int batch_size = input.size(0);
    int channels = input.size(1);
    int depth_out = input.size(2);
    int height_out = input.size(3);
    int width_out = input.size(4);

    int total_elements = batch_size * channels * depth_out * height_out * width_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_activation_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        scaling.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        channels,
        depth_out,
        height_out,
        width_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_activation_cuda(torch::Tensor input, torch::Tensor scaling, torch::Tensor bias);
"""

# Load the CUDA extension
fused_activation = load_inline(
    name='fused_activation',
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
        return fused_activation.fused_activation_cuda(x, self.scaling_factor, self.bias)