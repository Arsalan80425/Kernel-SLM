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
    pid = tl.program_id(0)
    # Compute the block index
    block_m = pid // (N // BLOCK)
    block_n = pid % (N // BLOCK)
    # Compute the block offset
    m = block_m * BLOCK
    n = block_n * BLOCK
    # Initialize the accumulator
    acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
    # Iterate over the K dimension
    for k in range(0, K, BLOCK):
        a = tl.load(A + m + k * strideA, (BLOCK, BLOCK), boundary_check=(0, 1))
        b = tl.load(B + k + n * strideB, (BLOCK, BLOCK), boundary_check=(0, 1))
        acc += tl.dot(a, b)
    # Store the result
    tl.store(C + m + n * strideC, acc)

# Triton kernel for Group Normalization
@triton.jit
def group_norm_kernel(x, mean, var, gamma, beta, N, C, H, W, group_size, stride_x, stride_mean, stride_var, stride_gamma, stride_beta):
    # Define block size
    BLOCK = 128
    # Compute the position in the matrix
    pid = tl.program_id(0)
    # Compute the block index
    block_n = pid // (C // BLOCK)
    block_c = pid % (C // BLOCK)
    # Compute the block offset
    n = block_n * BLOCK
    c = block_c * BLOCK
    # Compute the group index
    group = c // group_size
    # Compute the offset within the group
    offset = c % group_size
    # Compute the mean and variance
    mean_val = tl.load(mean + group * stride_mean)
    var_val = tl.load(var + group * stride_var)
    # Compute the gamma and beta
    gamma_val = tl.load(gamma + group * stride_gamma)
    beta_val = tl.load(beta + group * stride_beta)
    # Compute the normalization
    x_val = tl.load(x + n + offset * stride_x)
    x_norm = (x_val - mean_val) * tl.rsqrt(var_val + 1e-5)
    # Apply gamma and beta
    x_norm = x_norm * gamma_val + beta_val
    # Store the result
    tl.store(x + n + offset * stride_x, x_norm)

# Triton kernel for Min operation
@triton.jit
def min_kernel(x, min_val, N, C, H, W, stride_x, stride_min):
    # Define block size
    BLOCK = 128
    # Compute the position in the matrix
    pid = tl.program_id(0)
    # Compute the block index
    block_n = pid // (C // BLOCK)
    block_c = pid % (C // BLOCK)
    # Compute the block offset
    n = block_n * BLOCK
    c = block_c * BLOCK
    # Compute the min value
    min_val = tl.load(min_val + n * stride_min)
    # Compute the min
    x_val = tl.load(x + n + c * stride_x)
    min_val = tl.min(min_val, x_val)
    # Store the result
    tl.store(min_val + n * stride_min, min_val)

# Triton kernel for Bias addition
@triton.jit
def bias_add_kernel(x, bias, N, C, H, W, stride_x, stride_bias):
    # Define block size
    BLOCK = 128
    # Compute the position in the matrix
    pid = tl.program_id(0)
    # Compute the block index
    block_n = pid // (C // BLOCK)
    block_c = pid % (C // BLOCK)
    # Compute the block offset
    n = block_n * BLOCK
    c = block_c * BLOCK
    # Compute the bias value
    bias_val = tl.load(bias + c * stride_bias)
    # Compute the bias addition
    x_val = tl.load(x + n + c * stride_x)
    x_val += bias_val
    # Store the result
    tl.store(x + n + c * stride_x, x_val)

# Custom CUDA C++ kernel for GEMM (Matrix Multiplication)
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

__global__ void gemm_kernel(float* A, float* B, float* C, int M, int N, int K, int strideA, int strideB, int strideC, float scale) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            acc += A[row + k * strideA] * B[k + col * strideB];
        }
        C[row + col * strideC] = acc * scale;
    }
}
"""

# Custom CUDA C++ kernel for Group Normalization
cpp_sources += """
__global__ void group_norm_kernel(float* x, float* mean, float* var, float* gamma, float* beta, int N, int C, int H, int W, int group_size, int stride_x, int stride_mean, int stride_var, int stride_gamma, int stride_beta) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y * blockDim.y + threadIdx.y;
    if (n < N && c < C) {
        int group = c / group_size;
        int offset = c % group_size;
        float mean_val = mean[group * stride_mean];
        float var_val = var[group * stride_var];
        float gamma_val = gamma[group * stride_gamma];
        float beta_val = beta[group * stride_beta];
        float x_val = x[n + offset * stride_x];
        float x_norm = (x_val - mean_val) * rsqrtf(var_val + 1e-5);
        x_norm = x_norm * gamma_val + beta_val;
        x[n + offset * stride_x] = x_norm;
    }
}
"""

# Custom CUDA C++ kernel for Min operation
cpp_sources += """
__global__ void min_kernel(float* x, float* min_val, int N, int C, int H, int W, int stride_x, int stride_min) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y * blockDim.y + threadIdx.y;
    if (n < N && c < C) {
        float x_val = x[n + c * stride_x];
        float min_val = min_val[n * stride_min];
        min_val = fminf(min_val, x_val);
        min_val[n * stride_min] = min_val;
    }
}
"""

# Custom CUDA C++ kernel for Bias addition
cpp_sources += """
__global__ void bias_add_kernel(float* x, float* bias, int N, int C, int H, int W, int stride_x, int stride_bias) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y * blockDim.y + threadIdx.y;
    if (n < N && c < C) {
        float bias_val = bias[c * stride_bias];
        float x_val = x[n + c * stride_x];
        x_val += bias_val;
        x[n + c * stride_x] = x_val;
    }
}
"""

# Load the CUDA C++ kernels
load_inline(name="custom_kernels", cpp_sources=cpp_sources, functions=["gemm_kernel", "group_norm_kernel", "min_kernel", "bias_add_kernel"])

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, bias_shape):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_groups = num_groups
        self.bias_shape = bias_shape
        self.bias = nn.Parameter(torch.randn(bias_shape, dtype=torch.bfloat16))

    def forward(self, x):
        # GEMM (Matrix Multiplication)
        M = x.shape[0]
        K = self.in_features
        N = self.out_features
        strideA = K
        strideB = N
        strideC = N
        scale = 1.0
        grid = (triton.cdiv(M, 128), triton.cdiv(N, 128))
        gemm_kernel[grid](x, x, x, M, N, K, strideA, strideB, strideC, scale)

        # Group Normalization
        N = x.shape[0]
        C = x.shape[1]
        H = x.shape[2]
        W = x.shape[3]
        group_size = C // self.num_groups
        stride_x = H * W
        stride_mean = 1
        stride_var = 1
        stride_gamma = 1
        stride_beta = 1
        grid = (triton.cdiv(C, 128), triton.cdiv(N, 128))
        group_norm_kernel[grid](x, x, x, x, x, N, C, H, W, group_size, stride_x, stride_mean, stride_var, stride_gamma, stride_beta)

        # Min operation
        N = x.shape[0]
        C = x.shape[1]
        H = x.shape[2]
        W = x.shape[3]
        stride_x = H * W
        stride_min = 1
        grid = (triton.cdiv(N, 128), triton.cdiv(C, 128))
        min_kernel[grid](x, x, N, C, H, W, stride_x, stride_min)

        # Bias addition
        N = x.shape[0]
        C = x.shape[1]
        H = x.shape[2]
        W = x.shape[3]
        stride_x = H * W
        stride_bias = 1
        grid = (triton.cdiv(N, 128), triton.cdiv(C, 128))
        bias_add_kernel[grid](x, self.bias, N, C, H, W, stride_x, stride_bias)

        return x