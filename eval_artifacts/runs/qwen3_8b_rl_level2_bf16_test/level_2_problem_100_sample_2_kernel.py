import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused clamp and division
source = """
#include <torch/extension.h>

__global__ void clamp_divide_kernel(const float* input, float* output, float min_val, float divisor, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = input[idx];
        val = fmaxf(val, min_val);
        output[idx] = val / divisor;
    }
}

torch::Tensor clamp_divide_cuda(torch::Tensor input, float min_val, float divisor) {
    auto output = torch::empty_like(input);
    const int64_t size = input.numel();
    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;
    clamp_divide_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), min_val, divisor, size);
    return output;
}
"""

cpp_src = """
torch::Tensor clamp_divide_cuda(torch::Tensor input, float min_val, float divisor);
"""

# Load the CUDA extension
clamp_divide_extension = load_inline(
    name='clamp_divide_extension',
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
        x = clamp_divide_extension.clamp_divide_cuda(x, self.min_value, self.divisor)
        return x