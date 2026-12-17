import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused argmin reduction
source = """
#include <torch/extension.h>

__global__ void argmin_kernel(const float* input, int* output, int N, int M, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    int start = idx * M;
    float min_val = INFINITY;
    int min_idx = 0;

    for (int i = 0; i < M; ++i) {
        int pos = start + i * (dim == 1 ? M : 1);
        float val = input[pos];
        if (val < min_val) {
            min_val = val;
            min_idx = i;
        }
    }

    output[idx] = min_idx;
}

torch::Tensor argmin_cuda(torch::Tensor input, int dim) {
    int N = input.size(dim);
    int M = input.numel() / N;

    torch::Tensor output = torch::empty(N, input.options().dtype(torch::kInt64));
    int block_size = 256;
    int grid_size = (N + block_size - 1) / block_size;

    argmin_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<int64_t>(), N, M, dim);
    return output;
}
"""

cpp_src = """
torch::Tensor argmin_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
argmin_extension = load_inline(
    name='argmin_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['argmin_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return argmin_extension.argmin_cuda(x, self.dim)