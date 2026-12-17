import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused GEMM, GroupNorm, and Hardtanh
source = """
#include <torch/extension.h>

__global__ void fused_gemm_groupnorm_hardtanh_kernel(
    const float* A, const float* B, float* C,
    const float* gamma, const float* beta,
    float eps, float min_val, float max_val,
    int M, int K, int N, int G, int S
) {
    int batch = blockIdx.x;
    int group = threadIdx.x;

    // Calculate group offset in N dimension
    int group_offset = group * S;
    
    // Load gamma and beta for this group
    float gamma_val = gamma[group_offset];
    float beta_val = beta[group_offset];

    // Compute GEMM for this group
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        float a = A[batch * K + k];
        float b = B[k * N + group_offset];
        sum += a * b;
    }

    // GroupNorm calculation
    float mean = sum / K;
    float variance = 0.0f;
    for (int k = 0; k < K; ++k) {
        float val = (A[batch * K + k] * B[k * N + group_offset] - mean) * gamma_val + beta_val;
        C[batch * N + k * S + group] = val;
        variance += val * val;
    }
    variance /= K;
    variance = fminf(variance, 1e5.0f); // Prevent overflow
    float inv_std = rsqrtf(variance + eps);

    // Hardtanh with group normalization
    for (int k = 0; k < K; ++k) {
        float val = (A[batch * K + k] * B[k * N + group_offset] - mean) * gamma_val + beta_val;
        val = val * inv_std;
        C[batch * N + k * S + group] = fmaxf(fminf(val, max_val), min_val);
    }
}

torch::Tensor fused_gemm_groupnorm_hardtanh_cuda(
    torch::Tensor A, torch::Tensor B, torch::Tensor gamma, torch::Tensor beta,
    float eps, float min_val, float max_val
) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);
    int G = gamma.size(0);
    int S = N / G;

    auto C = torch::empty({M, G, S}, A.options());
    dim3 grid(M);
    dim3 block(G);

    fused_gemm_groupnorm_hardtanh_kernel<<<grid, block>>>(
        A.contiguous().data_ptr<float>(),
        B.contiguous().data_ptr<float>(),
        C.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        eps,
        min_val,
        max_val,
        M, K, N, G, S
    );

    return C.view({M, N});
}
"""

cpp_src = """
torch::Tensor fused_gemm_groupnorm_hardtanh_cuda(
    torch::Tensor A, torch::Tensor B, torch::Tensor gamma, torch::Tensor beta,
    float eps, float min_val, float max_val
);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_groupnorm_hardtanh_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, hardtanh_min, hardtanh_max):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.group_norm = nn.GroupNorm(num_groups, out_features)
        self.hardtanh = nn.Hardtanh(min_val=hardtanh_min, max_val=hardtanh_max)

    def forward(self, x):
        return fused_ops.fused_gemm_groupnorm_hardtanh_cuda(
            self.gemm.weight, self.gemm.bias,
            self.group_norm.weight, self.group_norm.bias,
            self.group_norm.eps,
            self.hardtanh.min_val, self.hardtanh.max_val
        )