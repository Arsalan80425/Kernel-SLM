import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused convolution + min + tanh operations
source = """
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>

__global__ void fused_min_tanh_kernel(const float *input, float *output, int batch_size, int out_channels, int height, int width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = idx / (height * width);
    int remainder = idx % (height * width);
    int h = remainder / width;
    int w = remainder % width;

    if (n >= batch_size || h >= height || w >= width) return;

    float min_val = INFINITY;
    for (int c = 0; c < out_channels; ++c) {
        int input_idx = n * out_channels * height * width + c * height * width + h * width + w;
        min_val = fminf(min_val, input[input_idx]);
    }

    output[idx] = tanhf(min_val);
}

torch::Tensor fused_min_tanh_cuda(torch::Tensor input) {
    auto sizes = input.sizes();
    int batch_size = sizes[0];
    int out_channels = sizes[1];
    int height = sizes[2];
    int width = sizes[3];

    auto output = torch::empty({batch_size, 1, height, width}, input.options());
    int total_elements = batch_size * height * width;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_min_tanh_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        out_channels,
        height,
        width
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
        return fused_ops.fused_min_tanh_cuda(self.conv(x))