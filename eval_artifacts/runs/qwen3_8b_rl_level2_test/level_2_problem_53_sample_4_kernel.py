import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused GEMM + scaling + Hardtanh + GELU CUDA kernel
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_gemm_scale_hardtanh_gelu_kernel(const float* A, const float* B, float* C, float scaling_factor, float min_val, float max_val, int M, int K, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[row * K + k] * B[k * N + col];
    }
    sum *= scaling_factor;
    sum = fmaxf(min_val, fminf(sum, max_val));
    float gelu = 0.5f * sum * (1.0f + tanhf(0.7978845608f * (sum + 0.044715f * sum * sum * sum)));
    C[row * N + col] = gelu;
}

torch::Tensor fused_gemm_scale_hardtanh_gelu_cuda(torch::Tensor A, torch::Tensor B, float scaling_factor, float min_val, float max_val) {
    auto C = torch::empty({A.size(0), B.size(1)}, A.options());
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);
    const int block_size = 256;
    int grid_size = (M + block_size - 1) / block_size;
    fused_gemm_scale_hardtanh_gelu_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        scaling_factor,
        min_val,
        max_val,
        M,
        K,
        N
    );
    return C;
}
"""

cpp_src = """
torch::Tensor fused_gemm_scale_hardtanh_gelu_cuda(torch::Tensor A, torch::Tensor B, float scaling_factor, float min_val, float max_val);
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
        self.hardtanh_min = hardtanh_min
        self.hardtanh_max = hardtanh_max

    def forward(self, x):
        return fused_ops.fused_gemm_scale_hardtanh_gelu_cuda(
            self.gemm.weight,
            self.gemm.bias,
            self.scaling_factor,
            self.hardtanh_min,
            self.hardtanh_max
        )