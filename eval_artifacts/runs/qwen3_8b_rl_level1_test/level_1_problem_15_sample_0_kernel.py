import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused matmul and tril CUDA kernel
source = """
#include <torch/extension.h>

__global__ void matmul_tril_kernel(const float* A, const float* B, float* C, int M) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row >= M || col >= M) return;

    float sum = 0.0f;
    for (int k = 0; k < M; ++k) {
        if (k > row || k > col) break;
        sum += A[row * M + k] * B[k * M + col];
    }
    C[row * M + col] = sum;
}

torch::Tensor matmul_tril_cuda(torch::Tensor A, torch::Tensor B) {
    auto C = torch::zeros_like(A);
    int M = A.size(0);
    int block_size = 16;
    dim3 grid((M + block_size - 1) / block_size, (M + block_size - 1) / block_size);
    matmul_tril_kernel<<<grid, block_size>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M);
    return C;
}
"""

cpp_src = """
torch::Tensor matmul_tril_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
matmul_tril_ext = load_inline(
    name='matmul_tril_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['matmul_tril_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, A, B):
        return matmul_tril_ext.matmul_tril_cuda(A, B)