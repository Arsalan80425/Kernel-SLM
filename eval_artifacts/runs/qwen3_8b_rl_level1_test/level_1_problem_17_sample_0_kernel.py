import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for matrix multiplication
source = """
#include <torch/extension.h>

__global__ void matmul_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;

    int m = idx / N;
    int n = idx % N;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[m * K + k] * B[n * K + k];
    }
    C[m * N + n] = sum;
}

torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B) {
    auto C = torch::empty({A.size(0), B.size(0)}, A.options());
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);

    const int block_size = 256;
    int num_elements = M * N;
    int grid_size = (num_elements + block_size - 1) / block_size;

    matmul_kernel<<<grid_size, block_size>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, K, N);

    return C;
}
"""

cpp_src = """
torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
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

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return matmul_extension.matmul_cuda(A, B)