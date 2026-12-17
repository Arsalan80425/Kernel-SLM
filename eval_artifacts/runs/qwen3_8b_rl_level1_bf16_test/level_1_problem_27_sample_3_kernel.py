import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused SELU activation CUDA kernel
source = """
#include <torch/extension.h>

__global__ void selu_kernel(const float* input, float* output, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        const float x = input[idx];
        const float scale = 1.0507009873554804934193349852946f;
        const float alpha = 1.6732632423543772848170429916717f;
        
        const float abs_x = fabsf(x);
        const float linear = x * scale;
        const float saturated = (expf(alpha * abs_x) - 1.0f) * alpha;
        const float max_val = fmaxf(saturated, 0.0f);
        
        output[idx] = (x > 0.0f) ? linear : linear - max_val;
    }
}

torch::Tensor selu_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    const int num_elements = input.numel();
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;
    
    selu_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor selu_cuda(torch::Tensor input);
"""

# Load the CUDA extension
selu_extension = load_inline(
    name='selu_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['selu_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return selu_extension.selu_cuda(x)