import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused GEMM (A * B)
source = """
#include <torch/extension.h>

__global__ void gemm_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        float a = A[row * K + k];
        float b = B[k * N + col];
        sum += a * b;
    }
    C[row * N + col] = sum;
}

torch::Tensor gemm_cuda(torch::Tensor A, torch::Tensor B) {
    auto C = torch::empty({A.size(0), B.size(1)}, A.options());
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    const int block_size = 256;
    int grid_size = (M + block_size - 1) / block_size;

    for (int col = 0; col < N; ++col) {
        gemm_kernel<<<grid_size, block_size>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, K, N);
    }

    return C;
}
"""

cpp_src = """
torch::Tensor gemm_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the custom CUDA extension
gemm_extension = load_inline(
    name='gemm_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gemm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return gemm_extension.gemm_cuda(A, B)