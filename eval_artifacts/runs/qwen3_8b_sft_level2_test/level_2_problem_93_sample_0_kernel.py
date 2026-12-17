import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused element-wise operations
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(const float* input, float add_val, float* output, float multiply_val, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx] + add_val;
        val = fminf(val, 0.0f);
        float gelu = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));
        output[idx] = gelu * multiply_val;
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor input, float add_val, float multiply_val) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_ops_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), add_val, output.data_ptr<float>(), multiply_val, num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, float add_val, float multiply_val);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, add_value, multiply_value):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride)
        self.add_value = add_value
        self.multiply_value = multiply_value

    def forward(self, x):
        x = self.conv_transpose(x)
        x = fused_ops.fused_ops_cuda(x, self.add_value, self.multiply_value)
        return x