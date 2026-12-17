import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for sum reduction
source = """
#include <torch/extension.h>

__global__ void sum_reduce_kernel(const float* input, float* output, int N, int D, int M, int reduce_dim) {
    int tid = threadIdx.x;
    int block_idx = blockIdx.x;
    int n = block_idx / M;
    int m = block_idx % M;

    int input_idx = n * D * M + m * D + tid;
    float sum = 0.0f;

    // Sum over the reduce dimension
    for (int i = tid; i < D; i += blockDim.x) {
        sum += input[input_idx];
        input_idx += N * M;
    }

    // Warp-level reduction
    for (int offset = blockDim.x/2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        }
    }

    // Write to output if this thread is in the first warp
    if (tid == 0) {
        output[n * M + m] = sum;
    }
}

torch::Tensor sum_reduce_cuda(torch::Tensor input, int dim) {
    int N = input.size(dim);
    int M = 1;
    for (int i = 0; i < dim; ++i) M *= input.size(i);
    for (int i = dim + 1; i < input.dim(); ++i) M *= input.size(i);

    auto output = torch::empty({M, N}, input.options());
    int block_size = 256;
    int grid_size = M * N;

    sum_reduce_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N,
        input.size(dim),
        M,
        dim
    );

    return output;
}
"""

cpp_src = """
torch::Tensor sum_reduce_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
sum_reduce = load_inline(
    name='sum_reduce',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['sum_reduce_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return sum_reduce.sum_reduce_cuda(x, self.dim)