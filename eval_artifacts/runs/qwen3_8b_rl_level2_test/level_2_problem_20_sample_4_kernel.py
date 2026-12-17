import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(
    const float* input,
    const float* conv_output,
    const float* bias,
    float* output,
    int N,
    int C,
    int D,
    int H,
    int W
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * D * H * W) return;

    int n = idx / (C * D * H * W);
    int c = (idx / (D * H * W)) % C;
    int d = (idx / (H * W)) % D;
    int h = (idx / W) % H;
    int w = idx % W;

    float x = input[n * C * D * H * W + c * D * H * W + d * H * W + h * W + w];
    float conv_x = conv_output[n * C * D * H * W + c * D * H * W + d * H * W + h * W + w];
    float b = bias[c];

    // Sum
    float sum_x = conv_x + b;
    // Residual add
    sum_x += conv_x;
    // Multiply
    sum_x *= conv_x;
    // Residual add
    sum_x += conv_x;

    output[idx] = sum_x;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor conv_output, torch::Tensor bias) {
    auto output = torch::empty_like(conv_output);
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int num_elements = N * C * D * H * W;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        conv_output.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, D, H, W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor conv_output, torch::Tensor bias);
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = self.conv_transpose(x)
        return fused_ops.fused_ops_cuda(x, x, self.bias)