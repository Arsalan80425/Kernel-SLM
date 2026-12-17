import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused clamp and divide CUDA kernel
source = """
#include <torch/extension.h>

__global__ void clamp_divide_kernel(const float* input, float* output, float min_val, float divisor, int numel) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel) {
        float val = input[idx];
        val = fmaxf(val, min_val);
        output[idx] = val / divisor;
    }
}

torch::Tensor clamp_divide_cuda(torch::Tensor input, float min_val, float divisor) {
    auto output = torch::empty_like(input);
    int numel = input.numel();
    const int block_size = 256;
    int grid_size = (numel + block_size - 1) / block_size;
    clamp_divide_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), min_val, divisor, numel);
    return output;
}
"""

cpp_src = """
torch::Tensor clamp_divide_cuda(torch::Tensor input, float min_val, float divisor);
"""

# Load the CUDA extension
clamp_divide_ext = load_inline(
    name='clamp_divide_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['clamp_divide_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, min_value, divisor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.min_value = min_value
        self.divisor = divisor

    def forward(self, x):
        x = self.conv_transpose(x)
        return clamp_divide_ext.clamp_divide_cuda(x, self.min_value, self.divisor)