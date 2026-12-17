import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused operations
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_ops_kernel(
    const float* input,
    float add_val,
    float min_val,
    float multiply_val,
    float* output,
    int num_elements
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx] + add_val;
        val = fminf(val, min_val);
        val = 0.5f * (val + tanhf(val * 0.7978845608f));
        output[idx] = val * multiply_val;
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor input, float add_val, float min_val, float multiply_val) {
    torch::Tensor output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_ops_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        add_val,
        min_val,
        multiply_val,
        output.data_ptr<float>(),
        num_elements
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, float add_val, float min_val, float multiply_val);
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
        x = fused_ops.fused_ops_cuda(x, self.add_value, 0.0, self.multiply_value)
        return x