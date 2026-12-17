import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Mish activation
source = """
#include <torch/extension.h>

__global__ void mish_kernel(const float* input, float* output, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        float softplus = log1pf(expf(x));
        float mish = x * tanhf(softplus);
        output[idx] = mish;
    }
}

torch::Tensor mish_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;
    mish_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor mish_cuda(torch::Tensor input);
"""

# Load the CUDA extension
fused_mish_cuda = load_inline(
    name='fused_mish_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['mish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = self.conv(x)
        x = fused_mish_cuda.mish_cuda(x)
        x = fused_mish_cuda.mish_cuda(x)
        return x