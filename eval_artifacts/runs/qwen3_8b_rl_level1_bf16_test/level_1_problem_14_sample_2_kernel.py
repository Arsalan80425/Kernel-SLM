import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused matrix multiplication and triu operation
source = """
#include <torch/extension.h>

__global__ void triu_matmul_kernel(const float* A, const float* B, float* C, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int idx = i * N + j;

    if (i >= N || j >= N) {
        return;
    }

    float sum = 0.0f;
    for (int k = 0; k < N; ++k) {
        sum += A[i * N + k] * B[k * N + j];
    }

    C[idx] = sum;

    // Apply triu by setting lower elements to zero
    if (i > j) {
        C[idx] = 0.0f;
    }
}

torch::Tensor triu_matmul_cuda(torch::Tensor A, torch::Tensor B) {
    int N = A.size(0);
    auto C = torch::empty_like(A);
    int total_threads = N * N;

    const int block_size = 256;
    int grid_x = (N + block_size - 1) / block_size;
    int grid_y = (N + block_size - 1) / block_size;

    triu_matmul_kernel<<<grid_x, block_size>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), N);
    return C;
}
"""

cpp_src = """
torch::Tensor triu_matmul_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
triu_matmul_ext = load_inline(
    name='triu_matmul_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['triu_matmul_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        return triu_matmul_ext.triu_matmul_cuda(A, B)