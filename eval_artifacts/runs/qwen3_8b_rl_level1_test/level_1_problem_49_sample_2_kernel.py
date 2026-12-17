import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused max reduction
source = """
#include <torch/extension.h>

__global__ void max_reduce_kernel(const float* input, float* output, int N, int D1, int D2) {
    int total_elements = N * D1 * D2;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_elements) return;

    int n = tid / (D1 * D2);
    int remainder = tid % (D1 * D2);
    int d1 = remainder / D2;
    int d2 = remainder % D2;

    float max_val = -INFINITY;
    for (int i = d1; i < D1; i += blockDim.y) {
        max_val = fmaxf(max_val, input[n * D1 * D2 + i * D2 + d2]);
    }

    __shared__ float shm[256];
    int lane = threadIdx.x % 32;
    int wid = threadIdx.x / 32;

    shm[lane] = (wid == lane) ? max_val : -INFINITY;
    __syncthreads();

    max_val = fmaxf(max_val, (wid == lane) ? shm[lane] : -INFINITY);
    __syncthreads();

    if (wid == 0) {
        shm[0] = (lane == 0) ? max_val : -INFINITY;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        output[n] = (blockIdx.x == 0) ? shm[0] : -INFINITY;
    }
}

torch::Tensor max_reduce_cuda(torch::Tensor input, int dim) {
    int N = input.size(0);
    int D1 = input.size(dim);
    int D2 = input.numel() / (N * D1);

    auto output = torch::empty({N}, input.options());
    int total_elements = N * D1 * D2;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    max_reduce_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), N, D1, D2);
    return output;
}
"""

cpp_src = """
torch::Tensor max_reduce_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
max_reduce_extension = load_inline(
    name='max_reduce_extension',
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
        return max_reduce_extension.max_reduce_cuda(x, self.dim)