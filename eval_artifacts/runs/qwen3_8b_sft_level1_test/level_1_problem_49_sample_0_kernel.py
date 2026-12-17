import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for max reduction
source = """
#include <torch/extension.h>

__global__ void max_reduce_kernel(const float* input, float* output, int N, int S) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;

    float max_val = -INFINITY;
    for (int i = tid; i < N * S; i += blockDim.x * gridDim.x) {
        int idx = i % S;
        max_val = fmaxf(max_val, input[i * S + idx]);
    }
    output[tid] = max_val;
}

torch::Tensor max_reduce_cuda(torch::Tensor input, int dim) {
    int N = input.size(dim);
    int S = 1;
    for (int d : input.sizes()) {
        if (d != N) S *= d;
    }
    torch::Tensor output = torch::empty({N}, input.options());
    int block_size = 256;
    int grid_size = (N + block_size - 1) / block_size;
    max_reduce_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        N,
        S
    );
    return output;
}
"""

cpp_src = """
torch::Tensor max_reduce_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
max_reduce = load_inline(
    name='max_reduce',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['max_reduce_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return max_reduce.max_reduce_cuda(x, self.dim)