import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused SELU activation
source = """
#include <torch/extension.h>

__global__ void selu_kernel(const float* input, float* output, int num_elements, float alpha, float scale) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        float abs_x = fabsf(x);
        float s = scale * (alpha * (expf(abs_x) - 1.0f) + 1.0f) * (x > 0.0f ? 1.0f : -1.0f);
        output[idx] = x > 0.0f ? s : s * alpha;
    }
}

torch::Tensor selu_cuda(torch::Tensor input, float alpha, float scale) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    selu_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements,
        alpha,
        scale
    );
    return output;
}
"""

cpp_src = """
torch::Tensor selu_cuda(torch::Tensor input, float alpha, float scale);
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
        return selu_extension.selu_cuda(x, 1.67326f, 1.0507f)  # SELU default parameters