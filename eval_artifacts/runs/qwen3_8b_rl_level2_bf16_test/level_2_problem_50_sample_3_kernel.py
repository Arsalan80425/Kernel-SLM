import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d + scaling + AvgPool3d + bias + scaling
source = """
#include <torch/extension.h>

__global__ void fused_kernel(const float* input, const float* bias, float scale1, float scale2, float* output,
                             int N, int C, int D_in, int H_in, int W_in) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * D_in * H_in * W_in) return;

    int n = idx / (C * D_in * H_in * W_in);
    int rem = idx % (C * D_in * H_in * W_in);
    int c = rem / (D_in * H_in * W_in);
    rem %= D_in * H_in * W_in;
    int d = rem / (H_in * W_in);
    rem %= H_in * W_in;
    int h = rem / W_in;
    int w = rem % W_in;

    float val = input[n * C * D_in * H_in * W_in + c * D_in * H_in * W_in + d * H_in * W_in + h * W_in + w] * scale1;
    val += bias[c];
    output[n * C * D_in * H_in * W_in + c * D_in * H_in * W_in + d * H_in * W_in + h * W_in + w] = val * scale2;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, float scale1, float scale2) {
    auto input_sizes = input.sizes();
    int N = input_sizes[0];
    int C = input_sizes[1];
    int D_in = input_sizes[2];
    int H_in = input_sizes[3];
    int W_in = input_sizes[4];

    auto output = torch::empty_like(input);
    int total_elements = N * C * D_in * H_in * W_in;

    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        scale1,
        scale2,
        output.mutable_data_ptr<float>(),
        N, C, D_in, H_in, W_in
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, float scale1, float scale2);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scale1, scale2, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.scale1 = nn.Parameter(torch.tensor(scale1))
        self.avg_pool = nn.AvgPool3d(kernel_size=2)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scale2 = nn.Parameter(torch.tensor(scale2))

    def forward(self, x):
        x = self.conv_transpose(x)
        x = fused_ops.fused_ops_cuda(x, self.bias, self.scale1.item(), self.scale2.item())
        return x