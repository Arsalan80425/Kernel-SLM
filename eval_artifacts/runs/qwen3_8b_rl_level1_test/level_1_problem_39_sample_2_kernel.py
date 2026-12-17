import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused L2 normalization
source = """
#include <torch/extension.h>

__global__ void l2_norm_kernel(const float* input, float* output, int rows, int cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    float sum = 0.0f;
    for (int i = 0; i < cols; ++i) {
        sum += input[row * cols + i] * input[row * cols + i];
    }

    float inv_norm = 1.0f / sqrtf(sum + 1e-8);  // Add epsilon for numerical stability
    for (int i = 0; i < cols; ++i) {
        output[row * cols + i] = input[row * cols + i] * inv_norm;
    }
}

torch::Tensor l2_norm_cuda(torch::Tensor input) {
    int rows = input.size(0);
    int cols = input.size(1);
    torch::Tensor output = torch::empty_like(input);

    const int block_size = 256;
    int grid_size = (rows + block_size - 1) / block_size;

    l2_norm_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), rows, cols);
    return output;
}
"""

cpp_src = """
torch::Tensor l2_norm_cuda(torch::Tensor input);
"""

# Load the CUDA extension
l2_norm_extension = load_inline(
    name='l2_norm_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['l2_norm_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return l2_norm_extension.l2_norm_cuda(x)