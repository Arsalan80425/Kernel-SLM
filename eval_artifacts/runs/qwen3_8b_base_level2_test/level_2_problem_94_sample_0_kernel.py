import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for GEMM (Matrix Multiplication)
@triton.jit
def gemm_kernel(A, B, C, M, N, K, strideA, strideB, strideC, alpha, beta):
    # Define the block size
    BLOCK = 128
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    # Compute the row and column indices
    row = pid * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, BLOCK)
    # Load A and B
    A = A + (row[:, None] * strideA[0] + col[None, :] * strideA[1])
    B = B + (row[:, None] * strideB[0] + col[None, :] * strideB[1])
    # Compute the product
    C = C + (row[:, None] * strideC[0] + col[None, :] * strideC[1])
    C = tl.load(C)
    for i in range(K // BLOCK):
        A = A + (i * BLOCK) * strideA[1]
        B = B + (i * BLOCK) * strideB[1]
        C = C + (i * BLOCK) * strideC[1]
        A_val = tl.load(A)
        B_val = tl.load(B)
        C_val = tl.load(C)
        C_val = alpha * tl.dot(A_val, B_val) + beta * C_val
        tl.store(C, C_val)
    return

# Triton kernel for Bias Add
@triton.jit
def bias_add_kernel(x, bias, y, M, N, strideX, strideBias, strideY):
    # Define the block size
    BLOCK = 128
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    # Compute the row and column indices
    row = pid * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, BLOCK)
    # Load x and bias
    x = x + (row[:, None] * strideX[0] + col[None, :] * strideX[1])
    bias = bias + (col[None, :] * strideBias[1])
    # Compute the sum
    y = y + (row[:, None] * strideY[0] + col[None, :] * strideY[1])
    y_val = tl.load(y)
    x_val = tl.load(x)
    bias_val = tl.load(bias)
    y_val = x_val + bias_val
    tl.store(y, y_val)
    return

# Triton kernel for Hardtanh
@triton.jit
def hardtanh_kernel(x, y, M, N, strideX, strideY):
    # Define the block size
    BLOCK = 128
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    # Compute the row and column indices
    row = pid * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, BLOCK)
    # Load x
    x = x + (row[:, None] * strideX[0] + col[None, :] * strideX[1])
    # Compute the activation
    y = y + (row[:, None] * strideY[0] + col[None, :] * strideY[1])
    x_val = tl.load(x)
    y_val = tl.where(x_val > 1.0, 1.0, x_val)
    y_val = tl.where(x_val < -1.0, -1.0, y_val)
    tl.store(y, y_val)
    return

# Triton kernel for Mish
@triton.jit
def mish_kernel(x, y, M, N, strideX, strideY):
    # Define the block size
    BLOCK = 128
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    # Compute the row and column indices
    row = pid * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, BLOCK)
    # Load x
    x = x + (row[:, None] * strideX[0] + col[None, :] * strideX[1])
    # Compute the activation
    y = y + (row[:, None] * strideY[0] + col[None, :] * strideY[1])
    x_val = tl.load(x)
    y_val = x_val * tl.tanh(tl.softplus(x_val))
    tl.store(y, y_val)
    return

# Triton kernel for GroupNorm
@triton.jit
def groupnorm_kernel(x, gamma, beta, mean, var, y, M, N, G, C, strideX, strideGamma, strideBeta, strideMean, strideVar, strideY):
    # Define the block size
    BLOCK = 128
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    # Compute the row and column indices
    row = pid * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, BLOCK)
    # Compute the group index
    group_idx = row // (C // G)
    # Compute the offset
    offset = group_idx * C + col
    # Load x
    x = x + (row[:, None] * strideX[0] + offset[None, :] * strideX[1])
    # Compute the mean and variance
    mean = mean + (group_idx * C + col) * strideMean[1]
    var = var + (group_idx * C + col) * strideVar[1]
    # Compute the normalized value
    y = y + (row[:, None] * strideY[0] + offset[None, :] * strideY[1])
    x_val = tl.load(x)
    mean_val = tl.load(mean)
    var_val = tl.load(var)
    y_val = (x_val - mean_val) * tl.rsqrt(var_val + 1e-5) * gamma + beta
    tl.store(y, y_val)
    return

# Custom CUDA C++ kernel for GEMM
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <math_constants.h>

__global__ void gemm_kernel(float* A, float* B, float* C, int M, int N, int K, int strideA, int strideB, int strideC, float alpha, float beta) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        float val = 0.0f;
        for (int i = 0; i < K; ++i) {
            val += A[row * strideA + i * strideA + col] * B[i * strideB + col * strideB + row];
        }
        C[row * strideC + col] = alpha * val + beta * C[row * strideC + col];
    }
}
"""

# Custom CUDA C++ kernel for Bias Add
cpp_sources += """
__global__ void bias_add_kernel(float* x, float* bias, float* y, int M, int N, int strideX, int strideBias, int strideY) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        y[row * strideY + col] = x[row * strideX + col] + bias[col * strideBias];
    }
}
"""

# Custom CUDA C++ kernel for Hardtanh
cpp_sources += """
__global__ void hardtanh_kernel(float* x, float* y, int M, int N, int strideX, int strideY) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        y[row * strideY + col] = fmaxf(fminf(x[row * strideX + col], 1.0f), -1.0f);
    }
}
"""

# Custom CUDA C++ kernel for Mish
cpp_sources += """
__global__ void mish_kernel(float* x, float* y, int M, int N, int strideX, int strideY) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        float x_val = x[row * strideX + col];
        float softplus = logf(1.0f + expf(x_val));
        float tanh_val = tanhf(softplus);
        y[row * strideY + col] = x_val * tanh_val;
    }
}
"""

# Custom CUDA C++ kernel for GroupNorm
cpp_sources += """
__global__ void groupnorm_kernel(float* x, float* gamma, float* beta, float* mean, float* var, float* y, int M, int N, int G, int C, int strideX, int strideGamma, int strideBeta, int strideMean, int strideVar, int strideY) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        int group_idx = row / (C / G);
        int offset = group_idx * C + col;
        float x_val = x[row * strideX + offset];
        float mean_val = mean[group_idx * C + col];
        float var_val = var[group_idx * C + col];
        y[row * strideY + offset] = (x_val - mean_val) * rsqrtf(var_val + 1e-5) * gamma[col * strideGamma] + beta[col * strideBeta];
    }
}
"""

# Load the CUDA C++ kernels
cpp_extension = load_inline(
    name="model_new",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=[
        "gemm_kernel",
        "bias_add_kernel",
        "hardtanh_kernel",
        "mish_kernel",
        "groupnorm_kernel"
    ],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape, num_groups):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias_shape = bias_shape
        self.num_groups = num_groups
        self.register_buffer('bias', torch.randn(out_features))
        self.register_buffer('gamma', torch.randn(out_features))
        self.register_buffer('beta', torch.randn(out_features))
        self.register_buffer('mean', torch.zeros(out_features))
        self.register_buffer('var', torch.ones(out_features))

    def forward(self, x):
        # GEMM
        M, K = x.shape
        N = self.out_features
        # Launch GEMM kernel
        grid = (M + 128 - 1) // 128, (N + 128 - 1) // 128
        cpp_extension.gemm_kernel(
            x, torch.randn(self.out_features, self.in_features), self.bias,
            M, N, K, x.stride(0), x.stride(1), self.bias.stride(0),
            1.0, 0.0
        )
        # Bias Add
        grid = (M + 128 - 1) // 128, (N + 128 - 1) // 128
        cpp_extension.bias_add_kernel(
            x, self.bias, x, M, N, x.stride(0), self.bias.stride(0), x.stride(0)
        )
        # Hardtanh
        grid = (M + 128 - 1) // 128, (N + 128 - 1) // 128
        cpp_extension.hardtanh_kernel(
            x, x, M, N, x.stride(0), x.stride(0)
        )
        # Mish
        grid = (M + 128 - 1) // 128, (N + 128 - 1) // 128
        cpp_extension.mish_kernel(
            x, x, M, N, x.stride(0), x.stride(0)
        )
        # GroupNorm
        grid = (M + 128 - 1) // 128, (N + 128 - 1) // 128
        cpp_extension.groupnorm_kernel(
            x, self.gamma, self.beta, self.mean, self.var, x,
            M, N, self.num_groups, self.out_features, x.stride(0),
            self.gamma.stride(0), self.beta.stride(0), self.mean.stride(0),
            self.var.stride(0), x.stride(0)
        )
        return x