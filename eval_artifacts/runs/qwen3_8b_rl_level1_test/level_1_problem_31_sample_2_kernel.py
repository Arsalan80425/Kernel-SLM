import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ELU activation
source = """
#include <torch/extension.h>

__global__ void elu_kernel(const float* input, float* output, float alpha, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        const float x = input[idx];
        output[idx] = (x > 0) ? x : alpha * (expf(x) - 1.0f);
    }
}

torch::Tensor elu_cuda(torch::Tensor input, float alpha) {
    auto output = torch::empty_like(input);
    const int64_t size = input.numel();
    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;
    elu_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), alpha, size);
    return output;
}
"""

cpp_src = """
torch::Tensor elu_cuda(torch::Tensor input, float alpha);
"""

# Load the CUDA extension
elu_extension = load_inline(
    name='elu_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['elu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, alpha: float = 1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return elu_extension.elu_cuda(x, self.alpha)