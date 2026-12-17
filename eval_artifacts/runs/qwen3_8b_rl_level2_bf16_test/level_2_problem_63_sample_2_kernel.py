import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused ReLU + division CUDA kernel
source = """
#include <torch/extension.h>

__global__ void fused_relu_div_kernel(const float* input, float* output, float divisor, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx];
        val = fmaxf(val, 0.0f);
        output[idx] = val / divisor;
    }
}

torch::Tensor fused_relu_div_cuda(torch::Tensor input, float divisor) {
    auto output = torch::empty_like(input);
    const int num_elements = input.numel();
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;
    
    fused_relu_div_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        divisor,
        num_elements
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_relu_div_cuda(torch::Tensor input, float divisor);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_relu_div_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, divisor):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.divisor = divisor

    def forward(self, x):
        x = self.linear(x)
        x = fused_ops.fused_relu_div_cuda(x, self.divisor)
        return x