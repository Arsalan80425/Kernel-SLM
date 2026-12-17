import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Optimized CUDA kernel for fused HardTanh with increased block size
source = """
#include <torch/extension.h>

__global__ void hardtanh_kernel(const float* input, float* output, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx];
        output[idx] = fmaxf(-1.0f, fminf(val, 1.0f));
    }
}

torch::Tensor hardtanh_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 512;  // Increased block size for better performance
    int grid_size = (num_elements + block_size - 1) / block_size;
    hardtanh_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor hardtanh_cuda(torch::Tensor input);
"""

# Load the optimized CUDA extension
hardtanh_extension = load_inline(
    name='hardtanh_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['hardtanh_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return hardtanh_extension.hardtanh_cuda(x)