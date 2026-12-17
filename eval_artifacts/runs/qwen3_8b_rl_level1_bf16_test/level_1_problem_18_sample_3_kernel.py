import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused transpose and matmul
source = """
#include <torch/extension.h>

__global__ void fused_matmul_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    int i = blockIdx.x;
    int j = blockIdx.y;
    int tid = threadIdx.x;

    if (i >= M || j >= N) return;

    float sum = 0.0f;
    for (int k = tid; k < K; k += blockDim.x) {
        sum += A[k * M + i] * B[j * K + k];
    }
    C[i * N + j] = sum;
}

torch::Tensor fused_matmul_cuda(torch::Tensor A, torch::Tensor B) {
    auto C = torch::empty({A.size(0), B.size(0)}, A.options());
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);
    const int block_size = 256;
    int num_blocks = (M * N + block_size - 1) / block_size;
    fused_matmul_kernel<<<num_blocks, block_size>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, K, N);
    return C;
}
"""

cpp_src = """
torch::Tensor fused_matmul_cuda(torch::Tensor A, torch::Tensor B);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_matmul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return fused_ops.fused_matmul_cuda(A, B)