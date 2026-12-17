import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Fused matrix multiplication CUDA kernel
source = """
#include <torch/extension.h>

__global__ void fused_matmul_kernel(const float* A, const float* B, float* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * N) return;

    int i = idx / N;
    int j = idx % N;

    float sum = 0.0f;
    for (int k = 0; k < N; ++k) {
        sum += A[i * N + k] * B[k * N + j];
    }
    C[i * N + j] = sum;
}

torch::Tensor fused_matmul_cuda(torch::Tensor A, torch::Tensor B) {
    int N = A.size(0);
    auto C = torch::empty({N, N}, A.options());
    int block_size = 256;
    int grid_size = (N * N + block_size - 1) / block_size;
    fused_matmul_kernel<<<grid_size, block_size>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), N);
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