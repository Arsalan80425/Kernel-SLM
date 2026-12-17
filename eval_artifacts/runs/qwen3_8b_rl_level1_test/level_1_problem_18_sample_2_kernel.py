import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM (A.T @ B.T)
source = """
#include <torch/extension.h>

__global__ void gemm_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= M || col >= N) return;

    float sum = 0.0f;
    for (int i = 0; i < K; ++i) {
        int idx_A = i * M + row;
        int idx_B = i * N + col;
        sum += A[idx_A] * B[idx_B];
    }
    C[row * N + col] = sum;
}

torch::Tensor gemm_cuda(torch::Tensor A, torch::Tensor B, int M, int K, int N) {
    auto C = torch::empty({M, N}, A.options());
    int block_size = 16;
    dim3 grid((M + block_size - 1) / block_size, (N + block_size - 1) / block_size);
    gemm_kernel<<<grid, block_size, 0, at::cuda::getCurrentCUDAStream()>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, K, N
    );
    return C;
}
"""

cpp_src = """
torch::Tensor gemm_cuda(torch::Tensor A, torch::Tensor B, int M, int K, int N);
"""

# Load the CUDA extension
fused_gemm = load_inline(
    name='fused_gemm',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gemm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        M = A.size(1)
        K = A.size(0)
        N = B.size(1)
        return fused_gemm.gemm_cuda(A, B, M, K, N)