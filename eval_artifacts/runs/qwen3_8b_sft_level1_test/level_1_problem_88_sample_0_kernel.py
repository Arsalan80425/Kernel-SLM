import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GELU and SiLU
source = """
#include <torch/extension.h>

__global__ void fused_gelu_silu_kernel(const float* input, float* output, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        float cdf = 0.5f * (1.0f + erff(x * 0.7071067811865475f));  // 1/sqrt(2)
        float gelu = x * cdf;
        float silu = gelu * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
        output[idx] = silu;
    }
}

torch::Tensor fused_gelu_silu_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_gelu_silu_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor fused_gelu_silu_cuda(torch::Tensor input);
"""

# Load the CUDA extension
fused_act = load_inline(
    name='fused_act',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gelu_silu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return fused_act.fused_gelu_silu_cuda(x)