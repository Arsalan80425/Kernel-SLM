import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM, scaling, Hardtanh, and GELU
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_gemm_hardtanh_gelu_kernel(
    const float* A, const float* B, float* C,
    float scaling_factor, float min_val, float max_val,
    int M, int K, int N
) {
    extern __shared__ float sA[];
    int row = blockIdx.x;
    int col = threadIdx.x;
    if (row >= M || col >= N) return;

    int lda = K;
    int ldb = N;
    int ldc = N;

    // Load matrix A row
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        sA[i] = A[row * lda + i];
    }
    __syncthreads();

    // Compute GEMM
    float sum = 0.0f;
    for (int i = 0; i < K; i++) {
        sum += sA[i] * B[i * ldb + col];
    }

    // Apply scaling, Hardtanh, and GELU
    float scaled = sum * scaling_factor;
    float clamped = fminf(fmaxf(scaled, min_val), max_val);
    float gelu = 0.5f * clamped * (1.0f + tanhf(0.7978845608f * (clamped + 0.044715f * clamped * clamped * clamped)));

    C[row * ldc + col] = gelu;
}

torch::Tensor fused_gemm_hardtanh_gelu_cuda(
    torch::Tensor A, torch::Tensor B, float scaling_factor, float min_val, float max_val
) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    auto C = torch::empty({M, N}, A.options());
    int block_size = 256;
    int grid_size = M;
    size_t shared_mem_size = K * sizeof(float);

    fused_gemm_hardtanh_gelu_kernel<<<grid_size, block_size, shared_mem_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        scaling_factor,
        min_val,
        max_val,
        M, K, N
    );

    return C;
}
"""

cpp_src = """
torch::Tensor fused_gemm_hardtanh_gelu_cuda(
    torch::Tensor A, torch::Tensor B, float scaling_factor, float min_val, float max_val
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_hardtanh_gelu_cuda'],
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
        return fused_ops.fused_gemm_hardtanh_gelu_cuda(
            self.gemm.weight, self.gemm.bias, self.scaling_factor,
            self.hardtanh.min_val, self.hardtanh.max_val
        )