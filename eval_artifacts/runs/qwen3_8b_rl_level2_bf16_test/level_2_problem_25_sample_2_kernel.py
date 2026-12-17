import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused convolution, min reduction, and Tanh operations
source = """
#include <torch/extension.h>

__global__ void fused_min_tanh_kernel(const float* input, float* output, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * H * W) return;

    float min_val = INFINITY;
    for (int c = threadIdx.y; c < C; c += blockDim.y) {
        int input_idx = idx + c * N * H * W;
        float val = input[input_idx];
        min_val = fminf(min_val, val);
    }

    float tanh_val = tanhf(min_val);
    int output_idx = idx + threadIdx.y * N * H * W;
    output[output_idx] = tanh_val;
}

torch::Tensor fused_min_tanh_cuda(torch::Tensor input) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    auto output = torch::empty({N, 1, H, W}, input.options());
    int total_elements = N * H * W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_min_tanh_kernel<<<grid_size, block_size, 0, at::cuda::getCurrentCUDAStream()>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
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
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = self.conv(x)
        x = fused_ops.fused_min_tanh_cuda(x)
        return x