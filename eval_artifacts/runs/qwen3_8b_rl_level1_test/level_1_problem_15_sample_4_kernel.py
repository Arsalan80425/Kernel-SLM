import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused matmul and tril operations
source = """
#include <torch/extension.h>

__global__ void matmul_tril_kernel(const float* A, const float* B, float* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * N) return;

    int i = idx / N;
    int j = idx % N;

    float sum = 0.0f;
    for (int k = 0; k < N; ++k) {
        sum += A[i * N + k] * B[k * N + j];
    }

    C[i * N + j] = (j <= i) ? sum : 0.0f;
}

torch::Tensor matmul_tril_cuda(torch::Tensor A, torch::Tensor B) {
    int N = A.size(0);
    torch::Tensor C = torch::empty({N, N}, A.options());

    int total_elements = N * N;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    matmul_tril_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        N
    );

    return C;
}
"""

cpp_src = """
torch::Tensor matmul_tril_cuda(torch::Tensor A, torch::Tensor B);
"""

# Compile and load the CUDA extension
matmul_tril_extension = load_inline(
    name='matmul_tril_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['matmul_tril_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        return matmul_tril_extension.matmul_tril_cuda(A, B)