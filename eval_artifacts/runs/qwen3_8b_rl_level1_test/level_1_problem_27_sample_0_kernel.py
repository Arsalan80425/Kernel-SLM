import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused SELU activation kernel
source = """
#include <torch/extension.h>

__global__ void selu_kernel(const float* input, float* output, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        const float alpha = 1.6732632423543772f;
        const float scale = 1.0507009873554805f;
        float abs_x = fabsf(x);
        float linear = scale * x;
        float saturated = (abs_x > alpha) ? (scale * alpha) : linear;
        output[idx] = (x > 0) ? saturated : (saturated - scale * alpha * (expf(x) - 1.0f));
    }
}

torch::Tensor selu_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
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
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return selu_extension.selu_cuda(x)