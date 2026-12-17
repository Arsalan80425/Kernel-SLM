import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused ReLU+HardSwish CUDA kernel
source = """
#include <torch/extension.h>

__global__ void relu_hardswish_kernel(const float* input, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx];
        val = fmaxf(val, 0.0f);
        float clamp_val = fminf(fmaxf((val + 3.0f) / 6.0f, 0.0f), 1.0f);
        output[idx] = val * clamp_val;
    }
}

torch::Tensor relu_hardswish_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    relu_hardswish_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor relu_hardswish_cuda(torch::Tensor input);
"""

# Load the CUDA extension
relu_hardswish = load_inline(
    name='relu_hardswish',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['relu_hardswish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = self.conv(x)
        return relu_hardswish.relu_hardswish_cuda(x)