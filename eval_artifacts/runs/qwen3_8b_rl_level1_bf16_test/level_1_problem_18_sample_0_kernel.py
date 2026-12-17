import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused transpose and matmul
source = """
#include <torch/extension.h>

__global__ void matmul_transpose_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= M || col >= N) return;

    float sum = 0.0f;
    for (int i = 0; i < K; ++i) {
        sum += A[i * M + row] * B[i * N + col];
    }
    C[row * N + col] = sum;
}

torch::Tensor matmul_transpose_cuda(torch::Tensor A, torch::Tensor B) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    auto C = torch::empty({M, N}, A.options());

    int block_size = 16;
    int grid_rows = (M + block_size - 1) / block_size;
    int grid_cols = (N + block_size - 1) / block_size;

    matmul_transpose_kernel<<<grid_rows, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        M, K, N
    );

    return C;
}
"""

cpp_src = """
torch::Tensor matmul_transpose_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
matmul_extension = load_inline(
    name='matmul_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['matmul_transpose_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return matmul_extension.matmul_transpose_cuda(A, B)