import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused lower triangular matrix multiplication
source = """
#include <torch/extension.h>

__global__ void fused_tril_matmul_kernel(const float* A, const float* B, float* C, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < N && j < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; ++k) {
            sum += A[i * N + k] * B[k * N + j];
        }
        C[i * N + j] = (i >= j) ? sum : 0.0f;
    }
}

torch::Tensor fused_tril_matmul_cuda(torch::Tensor A, torch::Tensor B) {
    int N = A.size(0);
    torch::Tensor C = torch::empty_like(A);
    int block_size = 32;
    dim3 block(block_size, block_size);
    dim3 grid((N + block_size - 1) / block_size, (N + block_size - 1) / block_size);
    fused_tril_matmul_kernel<<<grid, block>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), N);
    return C;
}
"""

cpp_src = """
torch::Tensor fused_tril_matmul_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
fused_tril = load_inline(
    name='fused_tril',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_tril_matmul_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        return fused_tril.fused_tril_matmul_cuda(A, B)