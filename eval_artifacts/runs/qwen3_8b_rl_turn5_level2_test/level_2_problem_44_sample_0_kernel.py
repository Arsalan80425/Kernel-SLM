import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused GMP and scalar multiply
source = """
#include <torch/extension.h>

__global__ void fused_gmp_mul_kernel(const float* input, float* output, int N, int C, int H, int W, float multiplier) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C) return;

    int n = idx / C;
    int c = idx % C;

    float sum = 0.0f;
    for (int i = 0; i < H; ++i) {
        for (int j = 0; j < W; ++j) {
            int input_idx = n * C * H * W + c * H * W + i * W + j;
            sum += input[input_idx];
        }
    }
    output[idx] = sum * multiplier / (H * W);
}

torch::Tensor fused_gmp_mul_cuda(torch::Tensor input, float multiplier) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    auto output = torch::empty({N, C, 1, 1}, input.options());
    int total_elements = N * C;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    fused_gmp_mul_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N,
        C,
        H,
        W,
        multiplier
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_gmp_mul_cuda(torch::Tensor input, float multiplier);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gmp_mul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, multiplier):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.multiplier = multiplier

    def forward(self, x):
        x = self.conv_transpose(x)
        x = fused_ops.fused_gmp_mul_cuda(x, self.multiplier)
        return x