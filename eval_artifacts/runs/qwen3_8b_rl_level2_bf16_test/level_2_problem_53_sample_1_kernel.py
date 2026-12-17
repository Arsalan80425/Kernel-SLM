import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM, scaling, Hardtanh, and GELU
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void gemm_hardtanh_gelu_kernel(
    const float* A, const float* B, const float* bias,
    float* output, int M, int K, int N, float scaling_factor,
    float min_val, float max_val) {
    
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (row >= M || col >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[row * K + k] * B[k * N + col];
    }
    sum += bias[col];
    sum *= scaling_factor;

    // Hardtanh
    float clamped = fmaxf(fminf(sum, max_val), min_val);

    // GELU approximation
    float gelu = clamped * 0.5f * (1.0f + tanhf(0.7978845608f * (clamped + 0.044715f * clamped * clamped * clamped)));

    output[row * N + col] = gelu;
}

torch::Tensor gemm_hardtanh_gelu_cuda(
    torch::Tensor A, torch::Tensor B, torch::Tensor bias,
    float scaling_factor, float min_val, float max_val) {
    
    auto output = torch::empty({A.size(0), B.size(1)}, A.options());
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    const int block_size = 16;
    dim3 grid((M + block_size - 1) / block_size, (N + block_size - 1) / block_size);

    gemm_hardtanh_gelu_kernel<<<grid, block_size>>(
        A.data_ptr<float>(), B.data_ptr<float>(), bias.data_ptr<float>(),
        output.data_ptr<float>(), M, K, N, scaling_factor, min_val, max_val
    );

    return output;
}
"""

cpp_src = """
torch::Tensor gemm_hardtanh_gelu_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias,
                                      float scaling_factor, float min_val, float max_val);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gemm_hardtanh_gelu_cuda'],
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
        A = self.gemm.weight
        B = self.gemm.weight.t()  # Transpose for GEMM
        bias = self.gemm.bias
        return fused_ops.gemm_hardtanh_gelu_cuda(
            x, B, bias, self.scaling_factor, self.hardtanh.min_val, self.hardtanh.max_val
        )