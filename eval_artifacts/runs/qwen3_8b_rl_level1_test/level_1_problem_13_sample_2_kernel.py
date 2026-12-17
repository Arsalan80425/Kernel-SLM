import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused matrix multiplication of symmetric matrices
source = """
#include <torch/extension.h>

__global__ void matmul_sym_kernel(const float* A, const float* B, float* C, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= N || col >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < N; ++k) {
        sum += A[row * N + k] * B[k * N + col];
    }
    C[row * N + col] = sum;
}

torch::Tensor matmul_sym_cuda(torch::Tensor A, torch::Tensor B) {
    int N = A.size(0);
    auto C = torch::empty_like(A);
    int block_size = 16;
    dim3 grid((N + block_size - 1) / block_size, (N + block_size - 1) / block_size);
    matmul_sym_kernel<<<grid, block_size, block_size * sizeof(float)>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), N
    );
    return C;
}
"""

cpp_src = """
torch::Tensor matmul_sym_cuda(torch::Tensor A, torch::Tensor B);
"""

# Compile and load the CUDA extension
matmul_cuda = load_inline(
    name='matmul_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['matmul_sym_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        return matmul_cuda.matmul_sym_cuda(A, B)