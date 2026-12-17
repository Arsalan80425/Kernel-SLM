import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused SELU activation
source = """
#include <torch/extension.h>

__global__ void selu_kernel(const float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float x = input[idx];
        float scale = 1.0507009873554804934193349852946f;
        float alpha = 1.6732632423543772848170429916717f;
        float abs_x = fabsf(x);
        float linear = scale * x;
        float saturated = (abs_x > alpha) ? (scale * alpha * (expf(abs_x) - 1.0f) / (expf(alpha) - 1.0f)) : 0.0f;
        output[idx] = (x > 0.0f) ? linear : linear - saturated;
    }
}

torch::Tensor selu_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int64_t size = input.numel();
    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    selu_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), size);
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
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return selu_extension.selu_cuda(x)