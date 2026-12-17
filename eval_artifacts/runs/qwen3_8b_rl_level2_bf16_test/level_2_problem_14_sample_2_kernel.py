import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM, division, sum, and scaling
source = """
#include <torch/extension.h>

__global__ void fused_gemm_div_sum_scale_kernel(const float* A, const float* B, float* C, int M, int K, float scaling_factor) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        sum += A[row * K + i] * B[i * K + threadIdx.y];
    }

    sum /= 2.0f;
    sum *= scaling_factor;
    C[row] = sum;
}

torch::Tensor fused_gemm_div_sum_scale_cuda(torch::Tensor A, torch::Tensor B, float scaling_factor) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);
    auto C = torch::empty({M}, A.options());

    int block_size = 256;
    int grid_size = (M + block_size - 1) / block_size;

    fused_gemm_div_sum_scale_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        M,
        K,
        scaling_factor
    );

    return C;
}
"""

cpp_src = """
torch::Tensor fused_gemm_div_sum_scale_cuda(torch::Tensor A, torch::Tensor B, float scaling_factor);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_div_sum_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scaling_factor):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(hidden_size, input_size))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_gemm_div_sum_scale_cuda(x, self.weight, self.scaling_factor)