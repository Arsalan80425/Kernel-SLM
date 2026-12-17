import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for matrix multiplication (custom implementation)
@triton.jit
def matmul_kernel(A, B, C, M, N, K, stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn, BLOCK_SIZE: tl.constexpr):
    # Each thread computes a single element of the output
    pid = tl.program_id(axis=0)
    # Compute the block index
    block_m = pid // (tl.num_programs(axis=0) // tl.num_programs(axis=1))
    block_n = pid % (tl.num_programs(axis=0) // tl.num_programs(axis=1))
    # Compute the block offset
    block_start_m = block_m * BLOCK_SIZE
    block_start_n = block_n * BLOCK_SIZE
    # Initialize accumulator
    acc = tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=tl.float32)
    # Iterate over the k dimension
    for k in range(0, K, BLOCK_SIZE):
        a = tl.load(A + block_start_m + k * stride_ak, mask=tl.arange(0, BLOCK_SIZE) < K - k, other=0.0)
        b = tl.load(B + k * stride_bk + block_start_n, mask=tl.arange(0, BLOCK_SIZE) < K - k, other=0.0)
        acc += tl.dot(a, b)
    # Write the result
    tl.store(C + block_start_m * stride_cm + block_start_n * stride_cn, acc)

# Triton kernel for Swish activation
@triton.jit
def swish_kernel(x, y, M, N, BLOCK_SIZE: tl.constexpr):
    # Each thread computes a single element of the output
    pid = tl.program_id(axis=0)
    # Compute the block index
    block_m = pid // (tl.num_programs(axis=0) // tl.num_programs(axis=1))
    block_n = pid % (tl.num_programs(axis=0) // tl.num_programs(axis=1))
    # Compute the block offset
    block_start_m = block_m * BLOCK_SIZE
    block_start_n = block_n * BLOCK_SIZE
    # Load the input
    x_block = tl.load(x + block_start_m + block_start_n * stride_xn, mask=tl.arange(0, BLOCK_SIZE) < M - block_m, other=0.0)
    # Compute Swish
    y_block = x_block * tl.sigmoid(x_block)
    # Write the result
    tl.store(y + block_start_m + block_start_n * stride_yn, y_block)

# Triton kernel for bias addition
@triton.jit
def bias_add_kernel(x, bias, y, M, N, BLOCK_SIZE: tl.constexpr):
    # Each thread computes a single element of the output
    pid = tl.program_id(axis=0)
    # Compute the block index
    block_m = pid // (tl.num_programs(axis=0) // tl.num_programs(axis=1))
    block_n = pid % (tl.num_programs(axis=0) // tl.num_programs(axis=1))
    # Compute the block offset
    block_start_m = block_m * BLOCK_SIZE
    block_start_n = block_n * BLOCK_SIZE
    # Load the input
    x_block = tl.load(x + block_start_m + block_start_n * stride_xn, mask=tl.arange(0, BLOCK_SIZE) < M - block_m, other=0.0)
    # Load the bias
    bias_block = tl.load(bias + block_start_n, mask=tl.arange(0, BLOCK_SIZE) < N - block_n, other=0.0)
    # Add bias
    y_block = x_block + bias_block
    # Write the result
    tl.store(y + block_start_m + block_start_n * stride_yn, y_block)

# Triton kernel for GroupNorm
@triton.jit
def group_norm_kernel(x, gamma, beta, mean, var, y, num_groups, M, N, C, GROUP_SIZE: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    # Each thread computes a single element of the output
    pid = tl.program_id(axis=0)
    # Compute the block index
    block_m = pid // (tl.num_programs(axis=0) // tl.num_programs(axis=1))
    block_n = pid % (tl.num_programs(axis=0) // tl.num_programs(axis=1))
    # Compute the block offset
    block_start_m = block_m * BLOCK_SIZE
    block_start_n = block_n * BLOCK_SIZE
    # Compute the group index
    group_idx = (block_m // (M // GROUP_SIZE)) * (N // GROUP_SIZE) + (block_n // (N // GROUP_SIZE))
    # Compute the offset within the group
    offset = block_start_m % (M // GROUP_SIZE) + (block_start_n % (N // GROUP_SIZE)) * (M // GROUP_SIZE)
    # Load the input
    x_block = tl.load(x + block_start_m + block_start_n * stride_xn, mask=tl.arange(0, BLOCK_SIZE) < M - block_m, other=0.0)
    # Compute normalization
    y_block = (x_block - mean[group_idx]) * tl.rsqrt(var[group_idx] + 1e-5) * gamma[group_idx] + beta[group_idx]
    # Write the result
    tl.store(y + block_start_m + block_start_n * stride_yn, y_block)

# Custom CUDA C++ kernel for matrix multiplication
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_profiler_api.h>

__global__ void matmul_kernel(float* A, float* B, float* C, int M, int N, int K) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        float val = 0.0f;
        for (int k = 0; k < K; ++k) {
            val += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = val;
    }
}
"""

# Custom CUDA C++ kernel for Swish activation
cpp_sources_swish = """
__global__ void swish_kernel(float* x, float* y, int M, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        y[row * N + col] = x[row * N + col] * __sigmoidf(x[row * N + col]);
    }
}
"""

# Custom CUDA C++ kernel for bias addition
cpp_sources_bias = """
__global__ void bias_add_kernel(float* x, float* bias, float* y, int M, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        y[row * N + col] = x[row * N + col] + bias[col];
    }
}
"""

# Custom CUDA C++ kernel for GroupNorm
cpp_sources_groupnorm = """
__global__ void group_norm_kernel(float* x, float* gamma, float* beta, float* mean, float* var, float* y, int num_groups, int M, int N, int C) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        int group_idx = (row / (M / num_groups)) * (N / num_groups) + (col / (N / num_groups));
        int offset = row % (M / num_groups) + (col % (N / num_groups)) * (M / num_groups);
        float x_val = x[row * N + col];
        float mean_val = mean[group_idx];
        float var_val = var[group_idx];
        float gamma_val = gamma[group_idx];
        float beta_val = beta[group_idx];
        y[row * N + col] = (x_val - mean_val) * __rsqrtf(var_val + 1e-5) * gamma_val + beta_val;
    }
}
"""

# Load the CUDA C++ kernels
matmul_kernel_cuda = load_inline(
    name="matmul_kernel",
    cpp_sources=cpp_sources,
    functions=["matmul_kernel"],
    verbose=False
)

swish_kernel_cuda = load_inline(
    name="swish_kernel",
    cpp_sources=cpp_sources_swish,
    functions=["swish_kernel"],
    verbose=False
)

bias_add_kernel_cuda = load_inline(
    name="bias_add_kernel",
    cpp_sources=cpp_sources_bias,
    functions=["bias_add_kernel"],
    verbose=False
)

group_norm_kernel_cuda = load_inline(
    name="group_norm_kernel",
    cpp_sources=cpp_sources_groupnorm,
    functions=["group_norm_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, bias_shape):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_groups = num_groups
        self.bias_shape = bias_shape
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.gamma = nn.Parameter(torch.randn(out_features))
        self.beta = nn.Parameter(torch.randn(out_features))
        self.mean = nn.Parameter(torch.zeros(out_features))
        self.var = nn.Parameter(torch.ones(out_features))

    def forward(self, x):
        # Matrix multiplication
        M = x.shape[0]
        N = self.in_features
        K = self.out_features
        C = self.out_features
        # Allocate output
        y = torch.empty((M, K), device=x.device, dtype=x.dtype)
        # Launch matmul kernel
        grid = (M, K)
        block = (128, 128)
        matmul_kernel_cuda(M, N, K, x.data_ptr(), self.weight.data_ptr(), y.data_ptr(), grid, block)
        # Swish activation
        swish_kernel_cuda(M, K, y.data_ptr(), y.data_ptr(), grid, block)
        # Bias addition
        bias_add_kernel_cuda(M, K, y.data_ptr(), self.bias.data_ptr(), y.data_ptr(), grid, block)
        # GroupNorm
        group_norm_kernel_cuda(M, K, C, self.gamma.data_ptr(), self.beta.data_ptr(), self.mean.data_ptr(), self.var.data_ptr(), y.data_ptr(), grid, block)
        return y