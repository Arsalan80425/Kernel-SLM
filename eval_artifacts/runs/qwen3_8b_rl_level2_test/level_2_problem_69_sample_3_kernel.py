import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused HardSwish + ReLU
source = """
#include <torch/extension.h>

__global__ void fused_hardswish_relu_kernel(float *input, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        float hardswish = x * __fdiv_rn(fmaxf(0.0f, fminf(x + 3.0f, 6.0f)) / 6.0f);
        input[idx] = fmaxf(0.0f, hardswish);
    }
}

torch::Tensor fused_hardswish_relu_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_hardswish_relu_kernel<<<grid_size, block_size>>>(output.data_ptr<float>(), num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor fused_hardswish_relu_cuda(torch::Tensor input);
"""

# Compile and load the CUDA extension
fused_activation = load_inline(
    name='fused_activation',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_hardswish_relu_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = self.conv(x)
        x = fused_activation.fused_hardswish_relu_cuda(x)
        return x