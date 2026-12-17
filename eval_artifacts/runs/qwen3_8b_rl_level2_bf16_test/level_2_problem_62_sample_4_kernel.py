import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused leaky ReLU and element-wise sum
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void leaky_relu_sum_kernel(const float* input, float* output, float negative_slope, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx];
        val = val > 0 ? val : val * negative_slope;
        output[idx] = val + val;  // Equivalent to x + x
    }
}

torch::Tensor leaky_relu_sum_cuda(torch::Tensor input, float negative_slope) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int num_blocks = (num_elements + block_size - 1) / block_size;
    leaky_relu_sum_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), negative_slope, num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor leaky_relu_sum_cuda(torch::Tensor input, float negative_slope);
"""

# Compile and load the CUDA extension
leaky_relu_sum = load_inline(
    name='leaky_relu_sum',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['leaky_relu_sum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_groups, eps=1e-5, negative_slope=0.01):
        super().__init__()
        self.fc = nn.Linear(input_size, hidden_size)
        self.gn = nn.GroupNorm(num_groups=num_groups, num_channels=hidden_size, eps=eps)
        self.leaky_relu = nn.LeakyReLU(negative_slope=negative_slope)

    def forward(self, x):
        x = self.fc(x)
        x = self.gn(x)
        x = leaky_relu_sum.leaky_relu_sum_cuda(x, self.leaky_relu.negative_slope)
        return x