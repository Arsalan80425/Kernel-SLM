import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused leaky_relu + add
source = """
#include <torch/extension.h>

__global__ void leaky_relu_add_kernel(const float* input, float* output, float negative_slope, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = input[idx];
        val = fmaxf(val, 0.0f) + fminf(val * negative_slope, 0.0f);
        output[idx] = val + val;
    }
}

torch::Tensor leaky_relu_add_cuda(torch::Tensor input, float negative_slope) {
    auto output = torch::empty_like(input);
    int64_t size = input.numel();
    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    leaky_relu_add_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), negative_slope, size);
    return output;
}
"""

cpp_src = """
torch::Tensor leaky_relu_add_cuda(torch::Tensor input, float negative_slope);
"""

# Load the CUDA extension
leaky_relu_add = load_inline(
    name='leaky_relu_add',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['leaky_relu_add_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_groups, eps=1e-5, negative_slope=0.01):
        super().__init__()
        self.fc = nn.Linear(input_size, hidden_size)
        self.gn = nn.GroupNorm(num_groups=num_groups, num_channels=hidden_size, eps=eps)
        self.leaky_relu_negative_slope = negative_slope

    def forward(self, x):
        x = self.fc(x)
        x = self.gn(x)
        x = leaky_relu_add.leaky_relu_add_cuda(x, self.leaky_relu_negative_slope)
        return x