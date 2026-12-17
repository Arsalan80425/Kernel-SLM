import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused GEMM, BatchNorm, GELU, and ReLU
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_gemm_bn_gelu_relu_kernel(
    const float *A, const float *B, const float *bias,
    const float *gamma, const float *beta,
    const float *running_mean, const float *running_var,
    float *output, int M, int K, int N, float eps) {
    
    const int row = blockIdx.x;
    if (row >= M) return;

    // GEMM: C = A * B + bias
    float *C = output + row * N;
    const float *A_row = A + row * K;
    const float *B_col = B;

    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += A_row[k] * B_col[k * N];
        }
        sum += bias[j];
        C[j] = sum;
    }

    // BatchNorm: normalize and apply affine
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float x = C[j];
        float inv_std = rsqrtf(running_var[j] + eps);
        float normalized = (x - running_mean[j]) * inv_std;
        C[j] = gamma[j] * normalized + beta[j];
    }

    // GELU + ReLU
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float x = C[j];
        float gelu = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
        C[j] = fmaxf(gelu, 0.0f);
    }
}

torch::Tensor fused_gemm_bn_gelu_relu_cuda(
    torch::Tensor A, torch::Tensor B, torch::Tensor bias,
    torch::Tensor gamma, torch::Tensor beta,
    torch::Tensor running_mean, torch::Tensor running_var, float eps) {
    
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);
    auto output = torch::empty({M, N}, A.options());

    const int block_size = 256;
    fused_gemm_bn_gelu_relu_kernel<<<M, block_size>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), bias.data_ptr<float>(),
        gamma.data_ptr<float>(), beta.data_ptr<float>(),
        running_mean.data_ptr<float>(), running_var.data_ptr<float>(),
        output.data_ptr<float>(), M, K, N, eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_bn_gelu_relu_cuda(
    torch::Tensor A, torch::Tensor B, torch::Tensor bias,
    torch::Tensor gamma, torch::Tensor beta,
    torch::Tensor running_mean, torch::Tensor running_var, float eps);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_bn_gelu_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.batch_norm = nn.BatchNorm1d(out_features)

    def forward(self, x):
        # Get parameters
        A = self.gemm.weight
        B = self.gemm.bias
        bias = self.batch_norm.bias
        gamma = self.batch_norm.weight
        beta = self.batch_norm.bias
        running_mean = self.batch_norm.running_mean
        running_var = self.batch_norm.running_var
        eps = self.batch_norm.eps
        
        # Execute fused kernel
        return fused_ops.fused_gemm_bn_gelu_relu_cuda(
            A, B, bias, gamma, beta, running_mean, running_var, eps
        )