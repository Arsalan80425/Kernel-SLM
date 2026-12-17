import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for matrix multiplication (GEMM)
@triton.jit
def gemm_kernel(A, B, C, M, N, K, strideA, strideB, strideC, scale, alpha, beta):
    # Define block size
    BLOCK = 128
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    num_block = tl.num_programs(axis=0)
    # Compute the row and column indices
    row = pid * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, BLOCK)
    # Load A and B
    A = A + row * strideA
    B = B + col * strideB
    # Initialize C
    C = C + row * strideC + col * strideC
    C = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
    # Compute the dot product
    for k in range(0, K, BLOCK):
        a = tl.load(A + k * strideA, mask=row < M, other=0.0)
        b = tl.load(B + k * strideB, mask=col < N, other=0.0)
        C += tl.dot(a, b)
    # Apply scale and add beta
    C = C * scale + beta
    # Store result
    tl.store(C, C)

# Triton kernel for batch normalization
@triton.jit
def batch_norm_kernel(x, mean, var, gamma, beta, out, M, N, strideX, strideMean, strideVar, strideGamma, strideBeta, strideOut, eps):
    # Define block size
    BLOCK = 128
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    num_block = tl.num_programs(axis=0)
    # Compute the row and column indices
    row = pid * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, BLOCK)
    # Load x
    x = x + row * strideX + col * strideX
    # Compute mean and var
    mean = mean + row * strideMean
    var = var + row * strideVar
    # Load gamma and beta
    gamma = gamma + row * strideGamma
    beta = beta + row * strideBeta
    # Compute normalization
    x = x - mean
    x = x * tl.rsqrt(var + eps)
    x = x * gamma + beta
    # Store result
    out = out + row * strideOut + col * strideOut
    tl.store(out, x)

# Custom CUDA C++ kernel for matrix multiplication (GEMM)
cpp_sources = """
#include <cuda_runtime.h>
#include <math_constants.h>

__global__ void gemm_kernel(float* A, float* B, float* C, int M, int N, int K, int strideA, int strideB, int strideC, float scale, float alpha, float beta) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;
    float val = 0.0f;
    for (int k = 0; k < K; ++k) {
        val += A[row * strideA + k] * B[col * strideB + k];
    }
    val = val * scale + beta;
    C[row * strideC + col] = val;
}
"""

# Custom CUDA C++ kernel for batch normalization
cpp_sources += """
__global__ void batch_norm_kernel(float* x, float* mean, float* var, float* gamma, float* beta, float* out, int M, int N, int strideX, int strideMean, int strideVar, int strideGamma, int strideBeta, int strideOut, float eps) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;
    float x_val = x[row * strideX + col];
    float mean_val = mean[row * strideMean];
    float var_val = var[row * strideVar];
    float gamma_val = gamma[row * strideGamma];
    float beta_val = beta[row * strideBeta];
    x_val = (x_val - mean_val) * rsqrtf(var_val + eps);
    x_val = x_val * gamma_val + beta_val;
    out[row * strideOut + col] = x_val;
}
"""

# Load the CUDA C++ kernels
load_inline(
    name="custom_kernels",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["gemm_kernel", "batch_norm_kernel"],
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scale_shape, eps=1e-5, momentum=0.1):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.scale = nn.Parameter(torch.randn(scale_shape))
        self.eps = eps
        self.momentum = momentum

    def forward(self, x):
        # GEMM (Matrix multiplication)
        M = x.shape[0]
        N = self.out_features
        K = self.in_features
        # Launch GEMM kernel
        grid = (triton.cdiv(M, 128), triton.cdiv(N, 128))
        gemm_kernel[grid](x, self.scale, x, M, N, K, x.stride(0), x.stride(1), x.stride(1), 1.0, 0.0)
        
        # Batch normalization
        # Compute mean and variance
        mean = torch.mean(x, dim=1)
        var = torch.var(x, dim=1, unbiased=False)
        # Apply batch normalization
        grid = (triton.cdiv(M, 128), triton.cdiv(N, 128))
        batch_norm_kernel[grid](x, mean, var, self.scale, torch.zeros_like(self.scale), x, M, N, x.stride(0), mean.stride(0), var.stride(0), self.scale.stride(0), torch.zeros_like(self.scale).stride(0), x.stride(0), self.eps)
        
        return x