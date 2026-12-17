import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM, scaling, Hardtanh, and GELU
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_gemm_scale_hardtanh_gelu_kernel(
    const float* A, const float* B, float* C, 
    float scaling_factor, int M, int K, int N) {
    
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= M || col >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[row * K + k] * B[k * N + col];
    }

    float val = sum * scaling_factor;
    val = fmaxf(fminf(val, 2.0f), -2.0f);  // Hardtanh
    float gelu = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));

    C[row * N + col] = gelu;
}

torch::Tensor fused_gemm_scale_hardtanh_gelu_cuda(
    torch::Tensor A, torch::Tensor B, float scaling_factor) {
    
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    auto C = torch::empty({M, N}, A.options());

    const int block_size = 16;
    int rows_per_block = (M + block_size - 1) / block_size;
    int cols_per_block = (N + block_size - 1) / block_size;

    fused_gemm_scale_hardtanh_gelu_kernel<<<rows_per_block, cols_per_block, block_size * block_size>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(),
        scaling_factor, M, K, N
    );

    return C;
}
"""

cpp_src = """
torch::Tensor fused_gemm_scale_hardtanh_gelu_cuda(torch::Tensor A, torch::Tensor B, float scaling_factor);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_scale_hardtanh_gelu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scaling_factor, hardtanh_min, hardtanh_max):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.scaling_factor = scaling_factor
        self.hardtanh = nn.Hardtanh(min_val=hardtanh_min, max_val=hardtanh_max)
        self.gelu = nn.GELU()

    def forward(self, x):
        return fused_ops.fused_gemm_scale_hardtanh_gelu_cuda(
            self.gemm.weight, self.gemm.bias, x, self.scaling_factor
        )