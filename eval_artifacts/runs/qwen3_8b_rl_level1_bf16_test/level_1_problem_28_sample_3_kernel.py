import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused HardSigmoid activation
source = """
#include <torch/extension.h>

__global__ void hardsigmoid_kernel(const float* input, float* output, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = idx; i < num_elements; i += blockDim.x * gridDim.x) {
        float x = input[i];
        float val = fmaxf(fminf((x + 3.0f) / 6.0f, 1.0f), 0.0f);
        output[i] = val;
    }
}

torch::Tensor hardsigmoid_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    hardsigmoid_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements
    );
    return output;
}
"""

cpp_src = """
torch::Tensor hardsigmoid_cuda(torch::Tensor input);
"""

# Compile and load the CUDA extension
hardsigmoid_extension = load_inline(
    name='hardsigmoid_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['hardsigmoid_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return hardsigmoid_extension.hardsigmoid_cuda(x)