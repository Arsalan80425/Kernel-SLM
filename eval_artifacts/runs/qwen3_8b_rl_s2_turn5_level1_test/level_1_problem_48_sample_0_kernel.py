import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Corrected CUDA kernel for mean reduction along a specific dimension
source = """
#include <torch/extension.h>

__global__ void mean_kernel(const float* input, float* output, int N, int D, int M, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * M) return;

    int n = idx / M;
    int m = idx % M;

    float sum = 0.0f;
    for (int k = 0; k < D; ++k) {
        int input_idx = n * D * M + k * M + m;
        sum += input[input_idx];
    }

    output[idx] = sum / D;
}

torch::Tensor mean_cuda(torch::Tensor input, int dim) {
    int N, D, M;
    switch (dim) {
        case 0: N = input.size(1), D = input.size(2), M = input.size(0); break;
        case 1: N = input.size(0), D = input.size(2), M = input.size(1); break;
        case 2: N = input.size(0), D = input.size(1), M = input.size(2); break;
        default: throw std::invalid_argument("Unsupported dimension");
    }

    auto output = torch::empty({N, M}, input.options());
    int total_elements = N * M;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    mean_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), N, D, M, dim);
    return output;
}
"""

cpp_src = """
torch::Tensor mean_cuda(torch::Tensor input, int dim);
"""

# Load the corrected CUDA extension
mean_extension = load_inline(
    name='mean_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['mean_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return mean_extension.mean_cuda(x, self.dim)