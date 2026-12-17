import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused Mish + Tanh activation
source = """
#include <torch/extension.h>
#include <cmath>

__global__ void fused_mish_tanh_kernel(const float* input, float* output, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        float softplus = logf(1.0f + expf(x));
        float mish = x * tanhf(softplus);
        output[idx] = tanhf(mish);
    }
}

torch::Tensor fused_mish_tanh_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_mish_tanh_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor fused_mish_tanh_cuda(torch::Tensor input);
"""

# Load the CUDA extension
fused_activation = load_inline(
    name='fused_activation',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_mish_tanh_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)

    def forward(self, x):
        x = self.conv(x)
        x = fused_activation.fused_mish_tanh_cuda(x)
        return x