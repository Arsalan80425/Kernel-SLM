import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused matrix multiplication
source = """
#include <torch/extension.h>

__global__ void fused_matmul_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int m = idx / N;
    int n = idx % N;

    if (m >= M || n >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[m * K + k] * B[n * K + k];
    }
    C[m * N + n] = sum;
}

torch::Tensor fused_matmul_cuda(torch::Tensor A, torch::Tensor B) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);
    auto C = torch::empty({M, N}, A.options());

    int num_elements = M * N;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_matmul_kernel<<<grid_size, block_size>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, K, N);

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