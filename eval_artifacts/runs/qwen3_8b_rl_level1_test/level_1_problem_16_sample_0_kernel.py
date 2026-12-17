import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused GEMM with transposed A
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void gemm_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= M || j >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[k * M + i] * B[k * N + j];
    }
    C[i * N + j] = sum;
}

torch::Tensor gemm_cuda(torch::Tensor A, torch::Tensor B) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    auto C = torch::empty({M, N}, A.options());
    int block_size = 16;
    int grid_size_x = (M + block_size - 1) / block_size;
    int grid_size_y = (N + block_size - 1) / block_size;

    gemm_kernel<<<grid_size_x, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        M, K, N
    );

    return C;
}
"""

cpp_src = """
torch::Tensor gemm_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
gemm_ext = load_inline(
    name='gemm_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gemm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return gemm_ext.gemm_cuda(A, B)