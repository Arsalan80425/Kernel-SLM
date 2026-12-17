import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM and scaling
source = """
#include <torch/extension.h>

__global__ void fused_gemm_scale_kernel(const float* A, const float* B, float* C, const float* scale, int M, int K, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum * scale[col];
    }
}

torch::Tensor fused_gemm_scale_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor scale) {
    int M = A.size(0);
    int K = A.size(1);
    int N = scale.size(0);
    auto C = torch::empty({M, N}, A.options());
    
    int block_size = 16;
    dim3 grid((M + block_size - 1) / block_size, (N + block_size - 1) / block_size);
    fused_gemm_scale_kernel<<<grid, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        scale.data_ptr<float>(),
        M, K, N
    );
    return C;
}

// CUDA kernel for fused batch norm
__global__ void fused_bn_kernel(const float* x, const float* gamma, const float* beta, const float* running_mean, const float* running_var, float eps, float* out, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float mean = running_mean[idx];
        float var = running_var[idx];
        float inv_std = rsqrtf(var + eps);
        out[idx] = (x[idx] - mean) * inv_std * gamma[idx] + beta[idx];
    }
}

torch::Tensor fused_bn_cuda(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta, torch::Tensor running_mean, torch::Tensor running_var, float eps) {
    int N = x.size(0);
    auto out = torch::empty_like(x);
    
    int block_size = 256;
    int grid_size = (N + block_size - 1) / block_size;
    fused_bn_kernel<<<grid_size, block_size>>>(
        x.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        eps,
        out.data_ptr<float>(),
        N
    );
    return out;
}
"""

cpp_src = """
torch::Tensor fused_gemm_scale_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor scale);
torch::Tensor fused_bn_cuda(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta, torch::Tensor running_mean, torch::Tensor running_var, float eps);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_scale_cuda', 'fused_bn_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scale_shape, eps=1e-5, momentum=0.1):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.scale = nn.Parameter(torch.randn(scale_shape))
        self.bn = nn.BatchNorm1d(out_features, eps=eps, momentum=momentum)

    def forward(self, x):
        x = fused_ops.fused_gemm_scale_cuda(self.gemm.weight, self.gemm.bias, x, self.scale)
        x = fused_ops.fused_bn_cuda(x, self.bn.weight, self.bn.bias, self.bn.running_mean, self.bn.running_var, self.bn.eps)
        return x