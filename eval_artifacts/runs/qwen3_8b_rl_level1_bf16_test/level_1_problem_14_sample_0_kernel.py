import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused matrix multiplication and triu
source = """
#include <torch/extension.h>

__global__ void triu_matmul_kernel(const float* A, const float* B, float* C, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= N || j >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < N; ++k) {
        if (k >= i && k <= j) {
            sum += A[i * N + k] * B[k * N + j];
        }
    }
    C[i * N + j] = sum;
}

torch::Tensor triu_matmul_cuda(torch::Tensor A, torch::Tensor B) {
    int N = A.size(0);
    auto C = torch::zeros({N, N}, A.options());
    
    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x, (N + block.y - 1) / block.y);
    
    triu_matmul_kernel<<<grid, block>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), N);
    return C;
}
"""

cpp_src = """
torch::Tensor triu_matmul_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
triu_matmul = load_inline(
    name='triu_matmul',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['triu_matmul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        return triu_matmul.triu_matmul_cuda(A, B)