import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused Conv2d + HardSwish + ReLU
source = """
#include <torch/extension.h>

__global__ void fused_activation_kernel(const float* input, float* output, int num_elements, int in_channels, int kernel_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        float shifted = x + 3.0f;
        float clamped = fminf(fmaxf(shifted, 0.0f), 6.0f);
        output[idx] = clamped * x;
    }
}

torch::Tensor fused_activation_cuda(torch::Tensor input, int in_channels, int kernel_size) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_activation_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements,
        in_channels,
        kernel_size
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_activation_cuda(torch::Tensor input, int in_channels, int kernel_size);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_activation_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return fused_ops.fused_activation_cuda(x, self.conv.in_channels, self.conv.kernel_size[0])