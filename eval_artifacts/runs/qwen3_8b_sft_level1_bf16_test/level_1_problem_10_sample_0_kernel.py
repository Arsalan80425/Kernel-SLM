import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused 3D tensor-matrix multiplication
source = """
#include <torch/extension.h>

__global__ void matmul_kernel(const float* A, const float* B, float* C, int N, int M, int K, int L) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = idx / (M * L);
    int remainder = idx % (M * L);
    int m = remainder / L;
    int l = remainder % L;

    if (n >= N || m >= M || l >= L) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[n * M * K + m * K + k] * B[k * L + l];
    }
    C[n * M * L + m * L + l] = sum;
}

torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B) {
    int N = A.size(0);
    int M = A.size(1);
    int K = A.size(2);
    int L = B.size(1);
    torch::Tensor C = torch::empty({N, M, L}, A.options());
    
    int total_elements = N * M * L;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    matmul_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        N, M, K, L
    );
    
    return C;
}
"""

cpp_src = """
torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B);
"""

# Compile and load the CUDA extension
matmul_extension = load_inline(
    name='matmul_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['matmul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        return matmul_extension.matmul_cuda(A, B)