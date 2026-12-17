import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for matrix multiplication (GEMM)
@triton.jit
def gemm_kernel(A, B, C, M, N, K, strideA, strideB, strideC, alpha, beta):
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
    # Store the result
    tl.store(C, C, mask=row < M, mask=col < N)

# Triton kernel for batch normalization
@triton.jit
def batch_norm_kernel(x, mean, var, gamma, beta, y, M, N, strideX, strideY, eps):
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
    mean = mean + row * strideX
    var = var + row * strideX
    # Compute gamma and beta
    gamma = gamma + row * strideY
    beta = beta + row * strideY
    # Compute y
    y = y + row * strideY + col * strideY
    # Compute the normalization
    inv_std = tl.rsqrt(var + eps)
    y = gamma * (x - mean) * inv_std + beta
    # Store the result
    tl.store(y, y, mask=row < M, mask=col < N)

# Triton kernel for softmax
@triton.jit
def softmax_kernel(x, y, M, N, strideX, strideY):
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
    # Compute the max
    max_val = tl.max(x, axis=1)
    # Compute the exp
    exp_val = tl.exp(x - max_val)
    # Compute the sum
    sum_val = tl.sum(exp_val, axis=1)
    # Compute the softmax
    y = y + row * strideY + col * strideY
    y = exp_val / sum_val
    # Store the result
    tl.store(y, y, mask=row < M, mask=col < N)

# Custom CUDA C++ kernel for matrix multiplication (GEMM)
cpp_sources = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__global__ void gemm_kernel(float* A, float* B, float* C, int M, int N, int K, int strideA, int strideB, int strideC, float alpha, float beta) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;
    float val = 0.0f;
    for (int k = 0; k < K; k++) {
        val += A[row * strideA + k] * B[k * strideB + col];
    }
    C[row * strideC + col] = alpha * val + beta * C[row * strideC + col];
}
"""

# Custom CUDA C++ kernel for batch normalization
cpp_sources += """
__global__ void batch_norm_kernel(float* x, float* mean, float* var, float* gamma, float* beta, float* y, int M, int N, int strideX, int strideY, float eps) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;
    float x_val = x[row * strideX + col];
    float mean_val = mean[row];
    float var_val = var[row];
    float gamma_val = gamma[row];
    float beta_val = beta[row];
    float inv_std = 1.0f / sqrt(var_val + eps);
    y[row * strideY + col] = gamma_val * (x_val - mean_val) * inv_std + beta_val;
}
"""

# Custom CUDA C++ kernel for softmax
cpp_sources += """
__global__ void softmax_kernel(float* x, float* y, int M, int N, int strideX, int strideY) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;
    float max_val = -1e30f;
    for (int i = 0; i < N; i++) {
        if (x[row * strideX + i] > max_val) max_val = x[row * strideX + i];
    }
    float sum_val = 0.0f;
    for (int i = 0; i < N; i++) {
        sum_val += exp(x[row * strideX + i] - max_val);
    }
    for (int i = 0; i < N; i++) {
        y[row * strideY + i] = exp(x[row * strideX + i] - max_val) / sum_val;
    }
}
"""

# Load the CUDA C++ kernels
load_inline(
    name="custom_kernels",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["gemm_kernel", "batch_norm_kernel", "softmax_kernel"],
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bn_eps=1e-5, bn_momentum=0.1, scale_shape=(1,)):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bn_eps = bn_eps
        self.bn_momentum = bn_momentum
        self.scale_shape = scale_shape
        self.scale = nn.Parameter(torch.ones(scale_shape))
        self.register_buffer("mean", torch.zeros(out_features))
        self.register_buffer("var", torch.ones(out_features))
        self.register_buffer("gamma", torch.ones(out_features))
        self.register_buffer("beta", torch.zeros(out_features))

    def forward(self, x):
        # GEMM
        M, K = x.shape
        N = self.out_features
        A = x
        B = torch.randn(N, K, device=x.device)
        C = torch.zeros(M, N, device=x.device)
        grid = (M, N)
        block = (128, 128)
        gemm_kernel[grid, block](A, B, C, M, N, K, A.stride(0), B.stride(0), C.stride(0), 1.0, 0.0)
        x = C

        # Batch normalization
        M, N = x.shape
        x = x.contiguous()
        mean = self.mean
        var = self.var
        gamma = self.gamma
        beta = self.beta
        y = torch.zeros(M, N, device=x.device)
        grid = (M, N)
        block = (128, 128)
        batch_norm_kernel[grid, block](x, mean, var, gamma, beta, y, M, N, x.stride(0), y.stride(0), self.bn_eps)
        x = y

        # Scale
        x = x * self.scale

        # Softmax
        M, N = x.shape
        x = x.contiguous()
        y = torch.zeros(M, N, device=x.device)
        grid = (M, N)
        block = (128, 128)
        softmax_kernel[grid, block](x, y, M, N, x.stride(0), y.stride(0))
        x = y

        return x