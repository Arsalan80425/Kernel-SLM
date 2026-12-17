import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ReLU and bias addition
source = """
#include <torch/extension.h>

__global__ void relu_add_bias_kernel(const float* input, const float* bias, float* output, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * C * H * W) {
        int n = idx / (C * H * W);
        int remainder = idx % (C * H * W);
        int c = remainder / (H * W);
        remainder %= H * W;
        int h = remainder / W;
        int w = remainder % W;

        float val = input[idx];
        val = fmaxf(val, 0.0f);
        output[idx] = val + bias[c];
    }
}

torch::Tensor relu_add_bias_cuda(torch::Tensor input, torch::Tensor bias) {
    auto output = torch::empty_like(input);
    int total_elements = input.numel();
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    relu_add_bias_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor relu_add_bias_cuda(torch::Tensor input, torch::Tensor bias);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['relu_add_bias_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = self.conv(x)
        x = fused_ops.relu_add_bias_cuda(x, self.bias)
        return x