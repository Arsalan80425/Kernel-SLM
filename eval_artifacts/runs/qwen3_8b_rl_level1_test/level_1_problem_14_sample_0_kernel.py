import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused triu matrix multiplication
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask, WARP_SIZE);
    }
    return val;
}

__global__ void triu_matmul_kernel(const float* A, const float* B, float* C, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= N || j >= N) return;

    float sum = 0.0f;

    for (int k = 0; k < N; ++k) {
        if (k <= i && k <= j) {
            sum += A[i * N + k] * B[k * N + j];
        }
    }

    sum = warp_reduce_sum(sum);

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        C[i * N + j] = (i <= j) ? sum : 0.0f;
    }
}

torch::Tensor triu_matmul_cuda(torch::Tensor A, torch::Tensor B) {
    int N = A.size(0);
    auto C = torch::empty({N, N}, A.options());

    const int block_size = 32;
    int grid_x = (N + block_size - 1) / block_size;
    int grid_y = (N + block_size - 1) / block_size;

    triu_matmul_kernel<<<grid_x, block_size, block_size * sizeof(float)>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        N
    );

    return C;
}
"""

cpp_src = """
torch::Tensor triu_matmul_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
triu_matmul = load_inline(
    name='triu_matmul',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['triu_matmul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        return triu_matmul.triu_matmul_cuda(A, B)