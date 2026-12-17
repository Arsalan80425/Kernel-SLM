import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused matmul kernel
source = """
#include <torch/extension.h>

__global__ void fused_matmul_kernel(const float *A, const float *B, float *C, int M, int K, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;

    float sum = 0.0f;
    for (int i = threadIdx.z; i < K; i += blockDim.z) {
        sum += A[row * K + i] * B[i * N + col];
    }

    C[row * N + col] = sum;
}

torch::Tensor fused_matmul_cuda(torch::Tensor A, torch::Tensor B) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    auto C = torch::empty({M, N}, A.options());

    const int block_size = 256;
    int rows_per_block = (M + block_size - 1) / block_size;
    int cols_per_block = (N + block_size - 1) / block_size;

    dim3 grid(rows_per_block, cols_per_block);
    dim3 block(block_size, block_size, block_size);

    fused_matmul_kernel<<<grid, block>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, K, N);

    return C;
}
"""

cpp_src = """
torch::Tensor fused_matmul_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
fused_matmul = load_inline(
    name='fused_matmul',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_matmul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return fused_matmul.fused_matmul_cuda(A, B)