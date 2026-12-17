import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused GEMM, scaling, and batch normalization
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_gemm_scale_bn_kernel(const float *A, const float *B, const float *scale, float *C, 
                                           const float *gamma, const float *beta, const float *running_mean, 
                                           const float *running_var, float eps, int M, int K, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        float a = A[row * K + k];
        float b = B[k * N + col];
        sum += a * b * scale[col];
    }

    float inv_std = rsqrtf(running_var[col] + eps);
    float x = (sum - running_mean[col]) * inv_std * gamma[col] + beta[col];
    C[row * N + col] = x;
}

torch::Tensor fused_gemm_scale_bn_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor scale, 
                                       torch::Tensor gamma, torch::Tensor beta, torch::Tensor running_mean, 
                                       torch::Tensor running_var, float eps) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);
    auto C = torch::empty({M, N}, A.options());

    int threads = 256;
    int blocks = (M + threads - 1) / threads;

    fused_gemm_scale_bn_kernel<<<blocks, threads>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        scale.data_ptr<float>(),
        C.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        eps,
        M, K, N
    );

    return C;
}
"""

cpp_src = """
torch::Tensor fused_gemm_scale_bn_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor scale, 
                                       torch::Tensor gamma, torch::Tensor beta, torch::Tensor running_mean, 
                                       torch::Tensor running_var, float eps);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_scale_bn_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scale_shape, eps=1e-5, momentum=0.1):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.scale = nn.Parameter(torch.randn(scale_shape))
        self.bn = nn.BatchNorm1d(out_features, eps=eps, momentum=momentum)

    def forward(self, x):
        return fused_ops.fused_gemm_scale_bn_cuda(
            self.gemm.weight, 
            self.gemm.weight,  # Reuse weight as B
            self.scale,
            self.bn.weight,
            self.bn.bias,
            self.bn.running_mean,
            self.bn.running_var,
            self.bn.eps
        )