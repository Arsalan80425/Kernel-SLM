import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for min reduction
source = """
#include <torch/extension.h>

__global__ void min_reduce_kernel(const float *input, float *output, int N, int M, int K) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int stride = blockDim.x;

    float min_val = INFINITY;

    for (int i = tid; i < K; i += stride) {
        int idx = row * K * M + i * M;
        for (int j = 0; j < M; ++j) {
            float val = input[idx + j];
            min_val = fminf(min_val, val);
        }
    }

    __shared__ float shared_min[256];
    shared_min[tid] = min_val;
    __syncthreads();

    for (int s = blockDim.x/2; s>0; s>>=1) {
        if (tid < s) {
            shared_min[tid] = fminf(shared_min[tid], shared_min[tid + s]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[row] = shared_min[0];
    }
}

torch::Tensor min_reduce_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(dim == 1, "Only dim=1 is supported");

    int N = input.size(0);
    int M = input.size(2);
    int K = input.size(1);

    auto output = torch::empty({N, M}, input.options());
    int num_blocks = N * M;
    int block_size = 256;

    min_reduce_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, M, K
    );

    return output;
}
"""

cpp_src = """
torch::Tensor min_reduce_cuda(torch::Tensor input, int dim);
"""

# Compile and load the CUDA extension
min_reduce_extension = load_inline(
    name='min_reduce_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['min_reduce_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return min_reduce_extension.min_reduce_cuda(x, self.dim)