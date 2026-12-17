import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused 3D tensor-matrix multiplication
source = """
#include <torch/extension.h>

__global__ void fused_matmul_kernel(const float* A, const float* B, float* C, int N, int M, int K, int L) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * M * L) return;

    int n = idx / (M * L);
    int remainder = idx % (M * L);
    int m = remainder / L;
    int l = remainder % L;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[n * M * K + m * K + k] * B[k * L + l];
    }
    C[n * M * L + m * L + l] = sum;
}

torch::Tensor fused_matmul_cuda(torch::Tensor A, torch::Tensor B) {
    int N = A.size(0);
    int M = A.size(1);
    int K = A.size(2);
    int L = B.size(1);

    auto output = torch::empty({N, M, L}, A.options());

    int total_elements = N * M * L;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_matmul_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        output.data_ptr<float>(),
        N, M, K, L
    );

    return output;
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

    def forward(self, A, B):
        return fused_matmul.fused_matmul_cuda(A, B)