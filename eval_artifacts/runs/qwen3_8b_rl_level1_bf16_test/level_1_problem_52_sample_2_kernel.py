import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void argmin_kernel(const float* input, int* output, int dim, int D1, int D2, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = (N * D2) * blockDim.x;

    if (idx >= N * D2) return;

    int n = idx / D2;
    int d2 = idx % D2;

    float min_val = INFINITY;
    int min_idx = 0;

    for (int i = threadIdx.x; i < D1; i += blockDim.x) {
        int input_idx = n * D1 * D2 + i * D2 + d2;
        float val = input[input_idx];
        if (val < min_val) {
            min_val = val;
            min_idx = i;
        }
    }

    __shared__ float shared_min_val;
    __shared__ int shared_min_idx;

    if (threadIdx.x == 0) {
        shared_min_val = min_val;
        shared_min_idx = min_idx;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        output[idx] = shared_min_idx;
    }
}

torch::Tensor argmin_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(input.is_cuda(), "Input must be CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");

    int N = input.size(dim);
    int D1 = input.size(dim + 1);
    int D2 = input.size(dim + 2);

    auto output = torch::empty({N, D2}, input.options().dtype(torch::kInt64));
    int total_elements = N * D2;

    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    argmin_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.data_ptr<int64_t>(),
        dim,
        D1,
        D2,
        N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor argmin_cuda(torch::Tensor input, int dim);
"""

argmin_ext = load_inline(
    name='argmin_ext',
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
        return argmin_ext.argmin_cuda(x, self.dim)