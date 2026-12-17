import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_hardtanh_tanh_mean_kernel(const float* input, float* output, int N, int C, int H, int W, float min_val, float max_val) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C) return;

    float val = input[idx];
    val = fmaxf(min_val, fminf(val, max_val));
    val = tanhf(val);
    output[idx] = val;
}

torch::Tensor fused_hardtanh_tanh_mean_cuda(torch::Tensor input, float min_val, float max_val) {
    auto output = torch::empty_like(input);
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int total = N * C;

    const int block_size = 256;
    int grid_size = (total + block_size - 1) / block_size;

    fused_hardtanh_tanh_mean_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W, min_val, max_val
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_hardtanh_tanh_mean_cuda(torch::Tensor input, float min_val, float max_val);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_hardtanh_tanh_mean_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, maxpool_kernel_size, maxpool_stride, hardtanh_min, hardtanh_max):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.maxpool = nn.MaxPool2d(kernel_size=maxpool_kernel_size, stride=maxpool_stride)
        self.hardtanh = nn.Hardtanh(min_val=hardtanh_min, max_val=hardtanh_max)

    def forward(self, x):
        x = self.conv_transpose(x)
        x = self.maxpool(x)
        x = fused_ops.fused_hardtanh_tanh_mean_cuda(x, self.hardtanh.min_val, self.hardtanh.max_val)
        return x