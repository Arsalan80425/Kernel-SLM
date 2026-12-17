import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused activation and bias addition
source = """
#include <torch/extension.h>

__global__ void fused_activation_bias_kernel(const float* input, const float* bias, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx];
        // ReLU
        val = fmaxf(0.0f, val);
        // LeakyReLU
        val = (val > 0.0f) ? val : val * 0.01f;
        // GELU approximation
        float gelu = val * 0.5f * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));
        // Sigmoid
        val = 1.0f / (1.0f + expf(-gelu));
        // Add bias
        val += bias[idx % bias_dim];
        output[idx] = val;
    }
}

torch::Tensor fused_activation_bias_cuda(torch::Tensor input, torch::Tensor bias) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    int bias_dim = bias.size(0);
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_activation_bias_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), bias.data_ptr<float>(), output.data_ptr<float>(), num_elements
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
        super(ModelNew, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        # Custom CUDA convolution with bias and fused activation
        x = torch.nn.functional.conv3d(
            x, self.conv.weight, self.conv.bias, self.conv.stride, self.conv.padding, self.conv.dilation, self.conv.groups
        )
        x = fused_ops.fused_activation_bias_cuda(x, self.bias)
        return x