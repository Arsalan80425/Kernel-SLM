import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused subtraction and Mish activation
source = """
#include <torch/extension.h>

__global__ void subtract_mish_kernel(const float* input, float sub1, float sub2, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx] - sub1 - sub2;
        float softplus = logf(1.0f + expf(val));
        output[idx] = val * tanhf(softplus);
    }
}

torch::Tensor subtract_mish_cuda(torch::Tensor input, float sub1, float sub2) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    subtract_mish_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), sub1, sub2, output.data_ptr<float>(), num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor subtract_mish_cuda(torch::Tensor input, float sub1, float sub2);
"""

# Load the CUDA extension
subtract_mish_ext = load_inline(
    name='subtract_mish_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['subtract_mish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, subtract_value_1, subtract_value_2):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.subtract_value_1 = subtract_value_1
        self.subtract_value_2 = subtract_value_2

    def forward(self, x):
        x = self.conv(x)
        x = subtract_mish_ext.subtract_mish_cuda(x, self.subtract_value_1, self.subtract_value_2)
        return x