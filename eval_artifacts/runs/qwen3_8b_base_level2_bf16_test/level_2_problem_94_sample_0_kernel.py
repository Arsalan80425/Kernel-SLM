import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for GEMM (BF16 input, FP32 accumulator, BF16 output)
@triton.jit
def gemm_kernel(
    A, B, C,  # Input matrices
    M, N, K,  # Dimensions
    strideA, strideB, strideC,  # Strides
    acc_type: tl.dtype,  # Accumulator type
    out_type: tl.dtype,  # Output type
    num_warps: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    # Define the block size
    pid = tl.program_id(axis=0)
    num_block = tl.num_programs(axis=0)
    block_m = pid * BLOCK_SIZE
    block_n = 0
    block_k = 0

    # Compute the block indices
    block_m = pid * BLOCK_SIZE
    block_n = 0
    block_k = 0

    # Initialize the accumulator
    acc = tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=acc_type)

    # Iterate over the blocks
    for k in range(0, K, BLOCK_SIZE):
        # Load the B matrix block
        b = tl.load(B + k * strideB + tl.arange(0, BLOCK_SIZE), None, 1)
        b = b.to(tl.float32)

        # Load the A matrix block
        a = tl.load(A + block_k * strideA + tl.arange(0, BLOCK_SIZE), None, 1)
        a = a.to(tl.float32)

        # Compute the dot product
        acc += tl.dot(a, b)

        # Move to the next block
        block_k += 1

    # Store the result
    tl.store(C + block_m * strideC + tl.arange(0, BLOCK_SIZE), acc.to(out_type))

# Triton kernel for BiasAdd
@triton.jit
def bias_add_kernel(
    x, bias, out,  # Input and output
    M, N,  # Dimensions
    strideX, strideBias, strideOut,  # Strides
    num_warps: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    block_m = pid * BLOCK_SIZE
    block_n = 0

    # Initialize the output
    out = tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=tl.float32)

    # Iterate over the blocks
    for m in range(0, M, BLOCK_SIZE):
        # Load the x matrix block
        x_block = tl.load(x + m * strideX + tl.arange(0, BLOCK_SIZE), None, 1)
        x_block = x_block.to(tl.float32)

        # Load the bias
        bias_block = tl.load(bias + tl.arange(0, BLOCK_SIZE), None, 1)
        bias_block = bias_block.to(tl.float32)

        # Add the bias
        out += x_block + bias_block

        # Move to the next block
        block_m += 1

    # Store the result
    tl.store(out + block_m * strideOut + tl.arange(0, BLOCK_SIZE), out.to(tl.bfloat16))

# Triton kernel for Hardtanh
@triton.jit
def hardtanh_kernel(
    x, out,  # Input and output
    M, N,  # Dimensions
    strideX, strideOut,  # Strides
    num_warps: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    block_m = pid * BLOCK_SIZE
    block_n = 0

    # Initialize the output
    out = tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=tl.float32)

    # Iterate over the blocks
    for m in range(0, M, BLOCK_SIZE):
        # Load the x matrix block
        x_block = tl.load(x + m * strideX + tl.arange(0, BLOCK_SIZE), None, 1)
        x_block = x_block.to(tl.float32)

        # Apply Hardtanh
        x_block = tl.where(x_block > 1.0, 1.0, x_block)
        x_block = tl.where(x_block < -1.0, -1.0, x_block)

        # Store the result
        tl.store(out + block_m * strideOut + tl.arange(0, BLOCK_SIZE), x_block.to(tl.bfloat16))

# Triton kernel for Mish
@triton.jit
def mish_kernel(
    x, out,  # Input and output
    M, N,  # Dimensions
    strideX, strideOut,  # Strides
    num_warps: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    block_m = pid * BLOCK_SIZE
    block_n = 0

    # Initialize the output
    out = tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=tl.float32)

    # Iterate over the blocks
    for m in range(0, M, BLOCK_SIZE):
        # Load the x matrix block
        x_block = tl.load(x + m * strideX + tl.arange(0, BLOCK_SIZE), None, 1)
        x_block = x_block.to(tl.float32)

        # Apply Mish: x * tanh(ln(1 + exp(x)))
        x_exp = tl.exp(x_block)
        x_ln = tl.log(1.0 + x_exp)
        x_tanh = tl.tanh(x_ln)
        x_mish = x_block * x_tanh

        # Store the result
        tl.store(out + block_m * strideOut + tl.arange(0, BLOCK_SIZE), x_mish.to(tl.bfloat16))

# Triton kernel for GroupNorm
@triton.jit
def groupnorm_kernel(
    x, gamma, beta, mean, var, out,  # Input and output
    M, N, G,  # Dimensions
    strideX, strideGamma, strideBeta, strideMean, strideVar, strideOut,  # Strides
    num_warps: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    block_m = pid * BLOCK_SIZE
    block_n = 0

    # Initialize the output
    out = tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=tl.float32)

    # Iterate over the blocks
    for m in range(0, M, BLOCK_SIZE):
        # Load the x matrix block
        x_block = tl.load(x + m * strideX + tl.arange(0, BLOCK_SIZE), None, 1)
        x_block = x_block.to(tl.float32)

        # Compute mean and variance
        mean_block = tl.sum(x_block) / N
        var_block = tl.sum((x_block - mean_block) ** 2) / N

        # Normalize
        x_norm = (x_block - mean_block) / tl.sqrt(var_block + 1e-5)

        # Apply gamma and beta
        x_norm = x_norm * gamma + beta

        # Store the result
        tl.store(out + block_m * strideOut + tl.arange(0, BLOCK_SIZE), x_norm.to(tl.bfloat16))

# Custom CUDA C++ kernel for GEMM (BF16 input, FP32 accumulator, BF16 output)
cpp_sources = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__global__ void gemm_kernel(
    const half* A, const half* B, half* C,
    int M, int N, int K,
    int strideA, int strideB, int strideC,
    int BLOCK_SIZE
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float acc = 0.0f;
    for (int k = 0; k < K; k += BLOCK_SIZE) {
        float a = 0.0f;
        for (int i = 0; i < BLOCK_SIZE; ++i) {
            a += __half2float(A[row * strideA + k * strideA + i]);
        }

        float b = 0.0f;
        for (int i = 0; i < BLOCK_SIZE; ++i) {
            b += __half2float(B[col * strideB + k * strideB + i]);
        }

        acc += a * b;
    }

    C[row * strideC + col] = __float2half(acc);
}
"""

# Load the CUDA C++ kernel
gemm_kernel_cuda = load_inline(
    name="gemm_kernel",
    cpp_sources=cpp_sources,
    functions=["gemm_kernel"],
    verbose=False
)

# Custom CUDA C++ kernel for BiasAdd
cpp_sources_bias = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__global__ void bias_add_kernel(
    const half* x, const half* bias, half* out,
    int M, int N,
    int strideX, int strideBias, int strideOut,
    int BLOCK_SIZE
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float val = 0.0f;
    for (int i = 0; i < BLOCK_SIZE; ++i) {
        val += __half2float(x[row * strideX + i]);
    }

    val += __half2float(bias[col]);

    out[row * strideOut + col] = __float2half(val);
}
"""

# Load the CUDA C++ kernel
bias_add_kernel_cuda = load_inline(
    name="bias_add_kernel",
    cpp_sources=cpp_sources_bias,
    functions=["bias_add_kernel"],
    verbose=False
)

# Custom CUDA C++ kernel for Hardtanh
cpp_sources_hardtanh = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__global__ void hardtanh_kernel(
    const half* x, half* out,
    int M, int N,
    int strideX, int strideOut,
    int BLOCK_SIZE
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float val = __half2float(x[row * strideX + col]);

    if (val > 1.0f) val = 1.0f;
    if (val < -1.0f) val = -1.0f;

    out[row * strideOut + col] = __float2half(val);
}
"""

# Load the CUDA C++ kernel
hardtanh_kernel_cuda = load_inline(
    name="hardtanh_kernel",
    cpp_sources=cpp_sources_hardtanh,
    functions=["hardtanh_kernel"],
    verbose=False
)

# Custom CUDA C++ kernel for Mish
cpp_sources_mish = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void mish_kernel(
    const half* x, half* out,
    int M, int N,
    int strideX, int strideOut,
    int BLOCK_SIZE
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float val = __half2float(x[row * strideX + col]);

    float exp_val = expf(val);
    float ln_val = logf(1.0f + exp_val);
    float tanh_val = tanhf(ln_val);
    val = val * tanh_val;

    out[row * strideOut + col] = __float2half(val);
}
"""

# Load the CUDA C++ kernel
mish_kernel_cuda = load_inline(
    name="mish_kernel",
    cpp_sources=cpp_sources_mish,
    functions=["mish_kernel"],
    verbose=False
)

# Custom CUDA C++ kernel for GroupNorm
cpp_sources_groupnorm = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void groupnorm_kernel(
    const half* x, const half* gamma, const half* beta, const float* mean, const float* var, half* out,
    int M, int N, int G,
    int strideX, int strideGamma, int strideBeta, int strideMean, int strideVar, int strideOut,
    int BLOCK_SIZE
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int group = blockIdx.z * blockDim.z + threadIdx.z;

    if (group >= G) return;

    float sum = 0.0f;
    for (int i = 0; i < BLOCK_SIZE; ++i) {
        sum += __half2float(x[row * strideX + group * N + i * strideX + col]);
    }

    float mean_val = sum / N;
    mean[group * strideMean + 0] = mean_val;

    float var_val = 0.0f;
    for (int i = 0; i < BLOCK_SIZE; ++i) {
        float diff = __half2float(x[row * strideX + group * N + i * strideX + col]) - mean_val;
        var_val += diff * diff;
    }

    var_val /= N;
    var[group * strideVar + 0] = var_val;

    float inv_std = 1.0f / sqrtf(var_val + 1e-5);
    float gamma_val = __half2float(gamma[group * strideGamma + 0]);
    float beta_val = __half2float(beta[group * strideBeta + 0]);

    float x_norm = (__half2float(x[row * strideX + group * N + col]) - mean_val) * inv_std;
    x_norm = x_norm * gamma_val + beta_val;

    out[row * strideOut + group * N + col] = __float2half(x_norm);
}
"""

# Load the CUDA C++ kernel
groupnorm_kernel_cuda = load_inline(
    name="groupnorm_kernel",
    cpp_sources=cpp_sources_groupnorm,
    functions=["groupnorm_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape, num_groups):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias_shape = bias_shape
        self.num_groups = num_groups

        # Initialize parameters
        self.bias = nn.Parameter(torch.randn(bias_shape, dtype=torch.bfloat16))
        self.gamma = nn.Parameter(torch.randn(out_features, dtype=torch.bfloat16))
        self.beta = nn.Parameter(torch.randn(out_features, dtype=torch.bfloat16))
        self.mean = nn.Parameter(torch.zeros(out_features, dtype=torch.float32))
        self.var = nn.Parameter(torch.ones(out_features, dtype=torch.float32))

    def forward(self, x):
        # GEMM
        M = x.shape[0]
        N = self.in_features
        K = self.out_features
        strideA = N
        strideB = K
        strideC = self.out_features
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE), triton.cdiv(K, BLOCK_SIZE), 1)
        gemm_kernel[grid](x, self.bias, x, M, N, K, strideA, strideB, strideC, 128, 128)

        # Hardtanh
        M = x.shape[0]
        N = self.out_features
        strideX = N
        strideOut = N
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE), triton.cdiv(M, BLOCK_SIZE), 1)
        hardtanh_kernel[grid](x, x, M, N, strideX, strideOut, 128)

        # Mish
        M = x.shape[0]
        N = self.out_features
        strideX = N
        strideOut = N
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE), triton.cdiv(M, BLOCK_SIZE), 1)
        mish_kernel[grid](x, x, M, N, strideX, strideOut, 128)

        # GroupNorm
        M = x.shape[0]
        N = self.out_features
        G = self.num_groups
        strideX = N
        strideGamma = G
        strideBeta = G
        strideMean = G
        strideVar = G
        strideOut = N
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE), triton.cdiv(M, BLOCK_SIZE), triton.cdiv(G, BLOCK_SIZE))
        groupnorm_kernel[grid](x, self.gamma, self.beta, self.mean, self.var, x, M, N, G, strideX, strideGamma, strideBeta, strideMean, strideVar, strideOut, 128)

        return x