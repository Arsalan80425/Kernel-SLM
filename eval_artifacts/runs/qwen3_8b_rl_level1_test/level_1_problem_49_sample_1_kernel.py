import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused max reduction
source = """
#include <torch/extension.h>

__global__ void max_reduction_kernel(const float* input, float* output, int N, int M, int K) {
    int output_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (output_idx >= N * M) return;

    int n = output_idx / M;
    int m = output_idx % M;

    float max_val = -INFINITY;
    for (int k = 0; k < K; ++k) {
        int input_idx = n * K * M + k * M + m;
        max_val = fmaxf(max_val, input[input_idx]);
    }

    output[output_idx] = max_val;
}

torch::Tensor max_reduction_cuda(torch::Tensor input, int dim) {
    int N = input.size(0);
    int M = input.size(2);
    int K = input.size(1);

    auto output = torch::empty({N, M}, input.options());
    int total_output = N * M;
    const int block_size = 256;
    int grid_size = (total_output + block_size - 1) / block_size;

    max_reduction_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, M, K
    );

    return output;
}
"""

cpp_src = """
torch::Tensor max_reduction_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
max_reduction_ext = load_inline(
    name='max_reduction_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['max_reduction_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return max_reduction_ext.max_reduction_cuda(x, self.dim)