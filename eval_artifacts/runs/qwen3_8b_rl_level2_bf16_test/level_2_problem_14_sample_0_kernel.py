import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM, sum, and scaling
source = """
#include <torch/extension.h>

__global__ void fused_gemm_sum_kernel(const float* A, const float* B, float* C, float scaling_factor, int M, int K, int N) {
    int m = blockIdx.x;
    int n = threadIdx.x;

    if (m >= M || n >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[m*K + k] * B[n*K + k];
    }

    C[m*N + n] = (sum / 2.0f) * scaling_factor;
}

torch::Tensor fused_gemm_sum_cuda(torch::Tensor A, torch::Tensor B, float scaling_factor) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);

    auto C = torch::empty({M, N}, A.options());

    int block_size = 256;
    int grid_size = (N + block_size - 1) / block_size;

    fused_gemm_sum_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        scaling_factor,
        M,
        K,
        N
    );

    return C;
}
"""

cpp_src = """
torch::Tensor fused_gemm_sum_cuda(torch::Tensor A, torch::Tensor B, float scaling_factor);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_sum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scaling_factor):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(hidden_size, input_size))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_gemm_sum_cuda(x, self.weight, self.scaling_factor)