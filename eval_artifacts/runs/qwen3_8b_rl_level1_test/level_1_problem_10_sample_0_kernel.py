import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused matmul3d CUDA kernel
source = """
#include <torch/extension.h>

__global__ void matmul3d_kernel(const float *A, const float *B, float *C, int N, int M, int K, int L) {
    int n = blockIdx.x;
    int m = blockIdx.y;
    int l = threadIdx.x;

    if (n >= N || m >= M || l >= L) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[n * M * K + m * K + k] * B[k * L + l];
    }
    C[n * M * L + m * L + l] = sum;
}

torch::Tensor matmul3d_cuda(torch::Tensor A, torch::Tensor B) {
    int N = A.size(0);
    int M = A.size(1);
    int K = A.size(2);
    int L = B.size(1);

    torch::Tensor C = torch::empty({N, M, L}, A.options());

    int block_size = L;
    int grid_size_x = N;
    int grid_size_y = M;

    matmul3d_kernel<<<grid_size_x, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        N, M, K, L
    );

    return C;
}
"""

cpp_src = """
torch::Tensor matmul3d_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
matmul3d_extension = load_inline(
    name='matmul3d_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['matmul3d_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        return matmul3d_extension.matmul3d_cuda(A, B)