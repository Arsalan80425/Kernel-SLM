import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for SELU activation
source = """
#include <torch/extension.h>

__global__ void selu_kernel(const float* input, float* output, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        float scale = 1.0507009873554804934193349852946f;
        float alpha = 1.6732632423543772848170429916717f;
        output[idx] = (x > 0) ? scale * x : scale * alpha * (expf(x) - 1.0f);
    }
}

torch::Tensor selu_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    selu_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor selu_cuda(torch::Tensor input);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['selu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_ops.selu_cuda(x)