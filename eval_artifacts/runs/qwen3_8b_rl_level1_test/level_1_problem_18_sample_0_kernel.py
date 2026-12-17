import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused matrix transpose and matmul
source = """
#include <torch/extension.h>

__global__ void matmul_kernel(const float *A, const float *B, float *C, int M, int K, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;

    int i = idx / N;
    int j = idx % N;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        int a_idx = k * M + i;
        int b_idx = k * N + j;
        sum += A[a_idx] * B[b_idx];
    }
    C[idx] = sum;
}

torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);

    auto C = torch::empty({M, N}, A.options());
    int num_elements = M * N;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    matmul_kernel<<<grid_size, block_size>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, K, N);
    return C;
}
"""

cpp_src = """
torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B);
"""

# Compile and load the CUDA extension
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

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return matmul_ext.matmul_cuda(A, B)