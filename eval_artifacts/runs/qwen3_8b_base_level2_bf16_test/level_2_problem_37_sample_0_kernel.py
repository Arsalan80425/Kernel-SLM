import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for matrix multiplication (BF16 input, FP32 accumulator, BF16 output)
@triton.jit
def matmul_kernel(
    x, y, out,
    M, N, K,
    stride_x_m, stride_x_k,
    stride_y_k, stride_y_n,
    stride_out_m, stride_out_k,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    num_block_m = tl.cdiv(M, BLOCK_SIZE)
    block_m = pid % num_block_m
    block_n = pid // num_block_m

    # Compute the block offsets
    m_start = block_m * BLOCK_SIZE
    n_start = block_n * BLOCK_SIZE
    m_end = m_start + BLOCK_SIZE
    n_end = n_start + BLOCK_SIZE

    # Initialize accumulator
    acc = tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=tl.float32)

    # Load the x matrix
    x_block = tl.load(x + m_start + tl.arange(0, BLOCK_SIZE)[:, None] * stride_x_k + tl.arange(0, BLOCK_SIZE)[None, :], mask=tl.arange(0, BLOCK_SIZE)[:, None] < K, other=0.0)
    x_block = x_block.to(tl.float32)

    # Load the y matrix
    y_block = tl.load(y + tl.arange(0, BLOCK_SIZE)[None, :] * stride_y_k + n_start + tl.arange(0, BLOCK_SIZE), mask=tl.arange(0, BLOCK_SIZE)[None, :] < N, other=0.0)
    y_block = y_block.to(tl.float32)

    # Compute the matrix multiplication
    for k in range(0, K, BLOCK_SIZE):
        a = x_block
        b = y_block
        acc += tl.dot(a, b)
        x_block = tl.load(x + m_start + tl.arange(0, BLOCK_SIZE)[:, None] * stride_x_k + k + tl.arange(0, BLOCK_SIZE)[None, :], mask=tl.arange(0, BLOCK_SIZE)[:, None] < K, other=0.0)
        x_block = x_block.to(tl.float32)
        y_block = tl.load(y + tl.arange(0, BLOCK_SIZE)[None, :] * stride_y_k + n_start + k + tl.arange(0, BLOCK_SIZE), mask=tl.arange(0, BLOCK_SIZE)[None, :] < N, other=0.0)
        y_block = y_block.to(tl.float32)

    # Store the result
    tl.store(out + m_start + tl.arange(0, BLOCK_SIZE)[:, None] * stride_out_k + n_start + tl.arange(0, BLOCK_SIZE), acc.to(tl.bfloat16), mask=tl.arange(0, BLOCK_SIZE)[:, None] < M and tl.arange(0, BLOCK_SIZE)[None, :] < N)

# Triton kernel for Swish activation
@triton.jit
def swish_kernel(
    x, out,
    M, N,
    stride_x_m, stride_x_k,
    stride_out_m, stride_out_k,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    num_block_m = tl.cdiv(M, BLOCK_SIZE)
    block_m = pid % num_block_m
    block_n = pid // num_block_m

    m_start = block_m * BLOCK_SIZE
    n_start = block_n * BLOCK_SIZE
    m_end = m_start + BLOCK_SIZE
    n_end = n_start + BLOCK_SIZE

    x_block = tl.load(x + m_start + tl.arange(0, BLOCK_SIZE)[:, None] * stride_x_k + n_start + tl.arange(0, BLOCK_SIZE), mask=tl.arange(0, BLOCK_SIZE)[:, None] < M and tl.arange(0, BLOCK_SIZE)[None, :] < N, other=0.0)
    x_block = x_block.to(tl.float32)
    x_block = x_block / (1 + tl.exp(-x_block))
    tl.store(out + m_start + tl.arange(0, BLOCK_SIZE)[:, None] * stride_out_k + n_start + tl.arange(0, BLOCK_SIZE), x_block.to(tl.bfloat16), mask=tl.arange(0, BLOCK_SIZE)[:, None] < M and tl.arange(0, BLOCK_SIZE)[None, :] < N)

# Triton kernel for bias addition
@triton.jit
def bias_add_kernel(
    x, bias, out,
    M, N,
    stride_x_m, stride_x_k,
    stride_bias_n, stride_out_m, stride_out_k,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    num_block_m = tl.cdiv(M, BLOCK_SIZE)
    block_m = pid % num_block_m
    block_n = pid // num_block_m

    m_start = block_m * BLOCK_SIZE
    n_start = block_n * BLOCK_SIZE
    m_end = m_start + BLOCK_SIZE
    n_end = n_start + BLOCK_SIZE

    x_block = tl.load(x + m_start + tl.arange(0, BLOCK_SIZE)[:, None] * stride_x_k + n_start + tl.arange(0, BLOCK_SIZE), mask=tl.arange(0, BLOCK_SIZE)[:, None] < M and tl.arange(0, BLOCK_SIZE)[None, :] < N, other=0.0)
    x_block = x_block.to(tl.float32)
    bias_block = tl.load(bias + n_start + tl.arange(0, BLOCK_SIZE), mask=tl.arange(0, BLOCK_SIZE) < N, other=0.0)
    x_block += bias_block
    tl.store(out + m_start + tl.arange(0, BLOCK_SIZE)[:, None] * stride_out_k + n_start + tl.arange(0, BLOCK_SIZE), x_block.to(tl.bfloat16), mask=tl.arange(0, BLOCK_SIZE)[:, None] < M and tl.arange(0, BLOCK_SIZE)[None, :] < N)

# Triton kernel for GroupNorm
@triton.jit
def group_norm_kernel(
    x, gamma, beta, out,
    M, N, G,
    stride_x_m, stride_x_k,
    stride_gamma_g, stride_beta_g, stride_out_m, stride_out_k,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    num_block_m = tl.cdiv(M, BLOCK_SIZE)
    block_m = pid % num_block_m
    block_n = pid // num_block_m

    m_start = block_m * BLOCK_SIZE
    n_start = block_n * BLOCK_SIZE
    m_end = m_start + BLOCK_SIZE
    n_end = n_start + BLOCK_SIZE

    # Compute the group index
    group_idx = (n_start // (N // G)) % G
    gamma_val = tl.load(gamma + group_idx, mask=group_idx < G, other=0.0)
    beta_val = tl.load(beta + group_idx, mask=group_idx < G, other=0.0)

    # Load the x matrix
    x_block = tl.load(x + m_start + tl.arange(0, BLOCK_SIZE)[:, None] * stride_x_k + n_start + tl.arange(0, BLOCK_SIZE), mask=tl.arange(0, BLOCK_SIZE)[:, None] < M and tl.arange(0, BLOCK_SIZE)[None, :] < N, other=0.0)
    x_block = x_block.to(tl.float32)

    # Compute mean and variance
    mean = tl.sum(x_block, axis=1) / BLOCK_SIZE
    var = tl.sum((x_block - mean[:, None]) ** 2, axis=1) / BLOCK_SIZE

    # Normalize
    x_norm = (x_block - mean[:, None]) / tl.sqrt(var[:, None] + 1e-5)

    # Scale and shift
    x_norm = x_norm * gamma_val + beta_val

    # Store the result
    tl.store(out + m_start + tl.arange(0, BLOCK_SIZE)[:, None] * stride_out_k + n_start + tl.arange(0, BLOCK_SIZE), x_norm.to(tl.bfloat16), mask=tl.arange(0, BLOCK_SIZE)[:, None] < M and tl.arange(0, BLOCK_SIZE)[None, :] < N)

# Custom CUDA C++ kernel for matrix multiplication (BF16 input, FP32 accumulator, BF16 output)
cpp_sources = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__global__ void matmul_kernel(
    const half* x,
    const half* y,
    half* out,
    int M, int N, int K,
    int stride_x_m, int stride_x_k,
    int stride_y_k, int stride_y_n,
    int stride_out_m, int stride_out_k
) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int n = blockIdx.y * blockDim.y + threadIdx.y;

    if (m >= M || n >= N) return;

    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        float x_val = __half2float(x[m * stride_x_k + k]);
        float y_val = __half2float(y[k * stride_y_k + n]);
        acc += x_val * y_val;
    }

    out[m * stride_out_k + n] = __float2half(acc);
}
"""

# Load the CUDA C++ kernel
matmul_kernel_cuda = load_inline(
    name="matmul_kernel",
    cpp_sources=cpp_sources,
    functions=["matmul_kernel"],
    verbose=False
)

# Custom CUDA C++ kernel for Swish activation
cpp_sources_swish = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__global__ void swish_kernel(
    const half* x,
    half* out,
    int M, int N,
    int stride_x_m, int stride_x_k,
    int stride_out_m, int stride_out_k
) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int n = blockIdx.y * blockDim.y + threadIdx.y;

    if (m >= M || n >= N) return;

    float x_val = __half2float(x[m * stride_x_k + n]);
    float swish_val = x_val / (1.0f + __expf(-x_val));
    out[m * stride_out_k + n] = __float2half(swish_val);
}
"""

# Load the CUDA C++ kernel
swish_kernel_cuda = load_inline(
    name="swish_kernel",
    cpp_sources=cpp_sources_swish,
    functions=["swish_kernel"],
    verbose=False
)

# Custom CUDA C++ kernel for bias addition
cpp_sources_bias = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__global__ void bias_add_kernel(
    const half* x,
    const half* bias,
    half* out,
    int M, int N,
    int stride_x_m, int stride_x_k,
    int stride_bias_n,
    int stride_out_m, int stride_out_k
) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int n = blockIdx.y * blockDim.y + threadIdx.y;

    if (m >= M || n >= N) return;

    float x_val = __half2float(x[m * stride_x_k + n]);
    float bias_val = __half2float(bias[n]);
    float result = x_val + bias_val;
    out[m * stride_out_k + n] = __float2half(result);
}
"""

# Load the CUDA C++ kernel
bias_add_kernel_cuda = load_inline(
    name="bias_add_kernel",
    cpp_sources=cpp_sources_bias,
    functions=["bias_add_kernel"],
    verbose=False
)

# Custom CUDA C++ kernel for GroupNorm
cpp_sources_groupnorm = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void group_norm_kernel(
    const half* x,
    const half* gamma,
    const half* beta,
    half* out,
    int M, int N, int G,
    int stride_x_m, int stride_x_k,
    int stride_gamma_g, int stride_beta_g,
    int stride_out_m, int stride_out_k
) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int n = blockIdx.y * blockDim.y + threadIdx.y;

    if (m >= M || n >= N) return;

    int group_idx = (n / (N / G)) % G;
    float gamma_val = __half2float(gamma[group_idx]);
    float beta_val = __half2float(beta[group_idx]);

    float mean = 0.0f;
    float var = 0.0f;
    for (int k = 0; k < M; ++k) {
        float x_val = __half2float(x[k * stride_x_k + n]);
        mean += x_val;
        var += (x_val - mean / M) * (x_val - mean / M);
    }
    mean /= M;
    var /= M;

    float std = sqrtf(var + 1e-5);
    float x_norm = (x_val - mean) / std;
    float result = x_norm * gamma_val + beta_val;
    out[m * stride_out_k + n] = __float2half(result);
}
"""

# Load the CUDA C++ kernel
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
        self.bias = nn.Parameter(torch.randn(bias_shape).to(torch.bfloat16))
        self.register_buffer('gamma', torch.randn(out_features).to(torch.bfloat16))
        self.register_buffer('beta', torch.randn(out_features).to(torch.bfloat16))

    def forward(self, x):
        # Matrix multiplication
        M = x.size(0)
        N = self.in_features
        K = self.out_features
        out = torch.empty((M, K), dtype=torch.bfloat16, device=x.device)
        matmul_kernel_cuda(
            x, self.weight, out,
            M, K, N,
            x.stride(0), x.stride(1),
            self.weight.stride(0), self.weight.stride(1),
            out.stride(0), out.stride(1),
            grid=(triton.cdiv(M, 128), triton.cdiv(K, 128), 1)
        )
        
        # Swish activation
        swish_out = torch.empty((M, K), dtype=torch.bfloat16, device=x.device)
        swish_kernel_cuda(
            out, swish_out,
            M, K,
            out.stride(0), out.stride(1),
            swish_out.stride(0), swish_out.stride(1),
            grid=(triton.cdiv(M, 128), triton.cdiv(K, 128), 1)
        )
        
        # Bias addition
        bias_out = torch.empty((M, K), dtype=torch.bfloat16, device=x.device)
        bias_add_kernel_cuda(
            swish_out, self.bias, bias_out,
            M, K,
            swish_out.stride(0), swish_out.stride(1),
            self.bias.stride(0),
            bias_out.stride(0), bias_out.stride(1),
            grid=(triton.cdiv(M, 128), triton.cdiv(K, 128), 1)
        )
        
        # GroupNorm
        group_norm_out = torch.empty((M, K), dtype=torch.bfloat16, device=x.device)
        group_norm_kernel_cuda(
            bias_out, self.gamma, self.beta, group_norm_out,
            M, K, self.num_groups,
            bias_out.stride(0), bias_out.stride(1),
            self.gamma.stride(0), self.gamma.stride(0),
            group_norm_out.stride(0), group_norm_out.stride(1),
            grid=(triton.cdiv(M, 128), triton.cdiv(K, 128), 1)
        )
        
        return group_norm_out