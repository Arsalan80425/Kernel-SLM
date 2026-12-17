import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for GEMM (Matrix Multiplication)
@triton.jit
def gemm_kernel(A, B, C, M, N, K, strideA, strideB, strideC, scale):
    # Define block size
    BLOCK = 128
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    # Compute the row and column indices
    row = pid * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, BLOCK)
    # Load A and B
    A = A + (row * strideA)
    B = B + (col * strideB)
    # Compute C
    C = C + (row * strideC) + (col * strideC)
    # Compute the sum
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for k in range(0, K, BLOCK):
        a = tl.load(A + k * strideA, mask=row < M, other=0.0)
        b = tl.load(B + k * strideB, mask=col < N, other=0.0)
        acc += tl.dot(a, b)
    # Store the result
    tl.store(C, acc, mask=row < M)

# Triton kernel for Group Normalization
@triton.jit
def group_norm_kernel(x, mean, var, gamma, beta, N, C, H, W, group_size, stride_x, stride_mean, stride_var, stride_gamma, stride_beta):
    # Define block size
    BLOCK = 128
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    # Compute the row and column indices
    row = pid * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, BLOCK)
    # Compute the group index
    group_idx = (row // H) // (C // group_size)
    # Compute the offset
    offset = group_idx * group_size * H * W
    # Load x, mean, var, gamma, beta
    x = x + offset + (row * stride_x) + (col * stride_x)
    mean = mean + offset + (row * stride_mean) + (col * stride_mean)
    var = var + offset + (row * stride_var) + (col * stride_var)
    gamma = gamma + offset + (row * stride_gamma) + (col * stride_gamma)
    beta = beta + offset + (row * stride_beta) + (col * stride_beta)
    # Compute normalization
    x = x - tl.load(mean)
    x = x / tl.sqrt(var + 1e-5)
    x = x * tl.load(gamma) + tl.load(beta)
    # Store the result
    tl.store(x, x, mask=row < N)

# Triton kernel for Min operation
@triton.jit
def min_kernel(x, y, M, N, stride_x, stride_y):
    # Define block size
    BLOCK = 128
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    # Compute the row and column indices
    row = pid * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, BLOCK)
    # Load x and y
    x = x + (row * stride_x) + (col * stride_x)
    y = y + (row * stride_y) + (col * stride_y)
    # Compute min
    min_val = tl.load(x)
    for i in range(0, N, BLOCK):
        a = tl.load(x + i * stride_x, mask=col < N, other=0.0)
        min_val = tl.minimum(min_val, a)
    # Store the result
    tl.store(y, min_val, mask=row < M)

# Triton kernel for Bias addition
@triton.jit
def bias_add_kernel(x, bias, M, N, stride_x, stride_bias):
    # Define block size
    BLOCK = 128
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    # Compute the row and column indices
    row = pid * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, BLOCK)
    # Load x and bias
    x = x + (row * stride_x) + (col * stride_x)
    bias = bias + (row * stride_bias) + (col * stride_bias)
    # Compute bias addition
    x = x + tl.load(bias)
    # Store the result
    tl.store(x, x, mask=row < M)

# Custom CUDA C++ extension for GEMM
cpp_sources = """
#include <cuda_runtime.h>
#include <cublas_v2.h>

extern "C" __global__ void gemm_kernel(float* A, float* B, float* C, int M, int N, int K) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        float val = 0.0f;
        for (int k = 0; k < K; k++) {
            val += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = val;
    }
}
"""

# Custom CUDA C++ extension for Group Normalization
cpp_sources += """
extern "C" __global__ void group_norm_kernel(float* x, float* mean, float* var, float* gamma, float* beta, int N, int C, int H, int W, int group_size) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < N && col < C) {
        int group_idx = (row / H) / (C / group_size);
        int offset = group_idx * group_size * H * W;
        float x_val = x[offset + row * C + col];
        float mean_val = mean[offset + row * C + col];
        float var_val = var[offset + row * C + col];
        float gamma_val = gamma[offset + row * C + col];
        float beta_val = beta[offset + row * C + col];
        x_val = (x_val - mean_val) / sqrt(var_val + 1e-5);
        x_val = x_val * gamma_val + beta_val;
        x[offset + row * C + col] = x_val;
    }
}
"""

# Custom CUDA C++ extension for Min operation
cpp_sources += """
extern "C" __global__ void min_kernel(float* x, float* y, int M, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        float min_val = x[row * N + col];
        for (int i = 0; i < N; i++) {
            min_val = fminf(min_val, x[row * N + i]);
        }
        y[row * N + col] = min_val;
    }
}
"""

# Custom CUDA C++ extension for Bias addition
cpp_sources += """
extern "C" __global__ void bias_add_kernel(float* x, float* bias, int M, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        x[row * N + col] += bias[col];
    }
}
"""

# Load the CUDA C++ extensions
extensions = load_inline(
    name="model_new",
    cpp_sources=cpp_sources,
    functions=["gemm_kernel", "group_norm_kernel", "min_kernel", "bias_add_kernel"],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, bias_shape):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_groups = num_groups
        self.bias_shape = bias_shape
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        # GEMM
        M, K = x.shape
        N = self.out_features
        A = x.contiguous()
        B = torch.randn(K, N, device=x.device)
        C = torch.zeros(M, N, device=x.device)
        grid = (M, N)
        extensions.gemm_kernel(A, B, C, M, N, K, A.stride(0), B.stride(0), C.stride(0), 1.0)
        x = C

        # Group Normalization
        N, C, H, W = x.shape
        group_size = C // self.num_groups
        mean = torch.zeros(N, C, H, W, device=x.device)
        var = torch.zeros(N, C, H, W, device=x.device)
        gamma = torch.randn(N, C, H, W, device=x.device)
        beta = torch.randn(N, C, H, W, device=x.device)
        grid = (N, C)
        extensions.group_norm_kernel(x, mean, var, gamma, beta, N, C, H, W, group_size, x.stride(0), mean.stride(0), var.stride(0), gamma.stride(0), beta.stride(0))

        # Min operation
        M, C, H, W = x.shape
        y = torch.zeros(M, C, H, W, device=x.device)
        grid = (M, C)
        extensions.min_kernel(x, y, M, C, x.stride(0), y.stride(0))

        # Bias addition
        M, C, H, W = y.shape
        grid = (M, C)
        extensions.bias_add_kernel(y, self.bias, M, C)

        return y