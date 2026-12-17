import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused convolution, min, and tanh operations
source = """
#include <torch/extension.h>

__global__ void fused_min_tanh_kernel(const float* input, float* output, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * H * W) return;

    int n = idx / (H * W);
    int hw = idx % (H * W);
    int h = hw / W;
    int w = hw % W;

    float min_val = FLT_MAX;
    for (int c = 0; c < C; ++c) {
        int input_idx = n * C * H * W + c * H * W + h * W + w;
        min_val = fminf(min_val, input[input_idx]);
    }

    output[idx] = tanhf(min_val);
}

torch::Tensor fused_min_tanh_cuda(torch::Tensor input) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    auto output = torch::empty({N, 1, H, W}, input.options());

    int total_elements = N * H * W;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_min_tanh_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_min_tanh_cuda(torch::Tensor input);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_min_tanh_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = self.conv(x)
        x = fused_ops.fused_min_tanh_cuda(x)
        return x