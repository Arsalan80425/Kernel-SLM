import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused transpose + GEMM CUDA kernel
source = """
#include <torch/extension.h>

__global__ void fused_gemm_transpose_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M * N) return;

    int m = row / N;
    int n = row % N;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[k * M + m] * B[k * N + n];
    }
    C[row] = sum;
}

torch::Tensor fused_gemm_transpose_cuda(torch::Tensor A, torch::Tensor B) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    auto output = torch::empty({M, N}, A.options());
    int total_elements = M * N;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_gemm_transpose_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        output.data_ptr<float>(),
        M, K, N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_transpose_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_transpose_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return fused_ops.fused_gemm_transpose_cuda(A, B)