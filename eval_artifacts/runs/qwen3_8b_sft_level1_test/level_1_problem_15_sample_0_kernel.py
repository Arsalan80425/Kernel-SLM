import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused matrix multiplication and tril CUDA kernel
source = """
#include <torch/extension.h>

__global__ void fused_tril_matmul_kernel(const float* A, const float* B, float* C, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= N || col >= N) return;

    float val = 0.0f;
    for (int k = 0; k < N; ++k) {
        val += A[row * N + k] * B[k * N + col];
    }

    C[row * N + col] = (row >= col) ? val : 0.0f;
}

torch::Tensor fused_tril_matmul_cuda(torch::Tensor A, torch::Tensor B) {
    int N = A.size(0);
    auto C = torch::empty_like(A);
    const int block_size = 16;
    int rows_per_block = (N + block_size - 1) / block_size;
    dim3 grid((N + block_size - 1) / block_size, (N + block_size - 1) / block_size);
    fused_tril_matmul_kernel<<<grid, block_size>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), N
    );
    return C;
}
"""

cpp_src = """
torch::Tensor fused_tril_matmul_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_tril_matmul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        return fused_ops.fused_tril_matmul_cuda(A, B)