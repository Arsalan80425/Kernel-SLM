import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused Mish + Tanh activation
source = """
#include <torch/extension.h>

__global__ void mish_tanh_kernel(const float* input, float* output, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        // Compute Mish
        float softplus = logf(1.0f + expf(x));
        float mish = x * tanhf(softplus);
        // Apply Tanh
        output[idx] = tanhf(mish);
    }
}

torch::Tensor mish_tanh_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    mish_tanh_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor mish_tanh_cuda(torch::Tensor input);
"""

# Compile and load the CUDA extension
activation_ext = load_inline(
    name='activation_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['mish_tanh_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)

    def forward(self, x):
        x = self.conv(x)
        return activation_ext.mish_tanh_cuda(x)