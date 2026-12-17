import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused HardTanh
source = """
#include <torch/extension.h>

__global__ void hardtanh_kernel(const float* input, float* output, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = idx; i < num_elements; i += blockDim.x * gridDim.x) {
        output[i] = fminf(fmaxf(input[i], -1.0f), 1.0f);
    }
}

torch::Tensor hardtanh_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;
    hardtanh_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor hardtanh_cuda(torch::Tensor input);
"""

# Compile and load the CUDA extension
hardtanh_ext = load_inline(
    name='hardtanh_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['hardtanh_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return hardtanh_ext.hardtanh_cuda(x)