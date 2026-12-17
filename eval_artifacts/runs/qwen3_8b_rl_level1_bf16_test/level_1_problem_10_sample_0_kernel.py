import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused 3D tensor-matrix multiplication
source = """
#include <torch/extension.h>

__global__ void matmul_kernel(const float* A, const float* B, float* C, int N, int M, int K, int L) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_elements = N * M * L;
    if (idx >= total_elements) return;

    const int n = idx / (M * L);
    const int remainder = idx % (M * L);
    const int m = remainder / L;
    const int l = remainder % L;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        const int A_idx = n * M * K + m * K + k;
        const int B_idx = k * L + l;
        sum += A[A_idx] * B[B_idx];
    }
    C[idx] = sum;
}

torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B) {
    const int N = A.size(0);
    const int M = A.size(1);
    const int K = A.size(2);
    const int L = B.size(1);

    torch::Tensor C = torch::empty({N, M, L}, A.options());
    const int num_elements = N * M * L;
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;

    matmul_kernel<<<grid_size, block_size>>>(
        A.contiguous().data_ptr<float>(),
        B.contiguous().data_ptr<float>(),
        C.data_ptr<float>(),
        N, M, K, L
    );

    return C;
}
"""

cpp_src = """
torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
matmul_ext = load_inline(
    name='matmul_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['matmul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        return matmul_ext.matmul_cuda(A, B)