import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for GEMM with BF16 inputs and FP32 accumulators
@triton.jit
def gemm_kernel(
    A, B, C,  # Input matrices
    M, N, K,  # Dimensions
    strideA, strideB, strideC,  # Strides
    alpha, beta,  # Scaling factors
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    num_block = tl.num_programs(axis=0)
    block_m = pid * BLOCK_SIZE
    block_n = 0
    block_k = 0

    # Initialize accumulator
    acc = tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=tl.float32)

    # Iterate over blocks
    while block_m < M:
        # Load A matrix
        a = tl.load(A + block_m + tl.arange(0, BLOCK_SIZE), None, mask=tl.arange(0, BLOCK_SIZE) < M - block_m)
        a = a * alpha

        # Iterate over blocks
        while block_n < N:
            # Load B matrix
            b = tl.load(B + block_n + tl.arange(0, BLOCK_SIZE), None, mask=tl.arange(0, BLOCK_SIZE) < N - block_n)

            # Compute matrix multiplication
            acc += tl.dot(a, b)

            # Move to next block
            block_n += BLOCK_SIZE

        # Move to next block
        block_m += BLOCK_SIZE

    # Store result
    tl.store(C + block_m + tl.arange(0, BLOCK_SIZE), acc, mask=tl.arange(0, BLOCK_SIZE) < M - block_m)

# Triton kernel for Hardtanh
@triton.jit
def hardtanh_kernel(
    x, y,  # Input and output matrices
    M, N,  # Dimensions
    min_val, max_val,  # Hardtanh parameters
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    num_block = tl.num_programs(axis=0)
    block_m = pid * BLOCK_SIZE
    block_n = 0

    while block_m < M:
        # Load x matrix
        x_block = tl.load(x + block_m + tl.arange(0, BLOCK_SIZE), None, mask=tl.arange(0, BLOCK_SIZE) < M - block_m)

        # Iterate over blocks
        while block_n < N:
            # Apply Hardtanh
            y_block = tl.where(x_block < min_val, min_val, x_block)
            y_block = tl.where(x_block > max_val, max_val, y_block)

            # Store result
            tl.store(y + block_m + block_n + tl.arange(0, BLOCK_SIZE), y_block, mask=tl.arange(0, BLOCK_SIZE) < N - block_n)

            # Move to next block
            block_n += BLOCK_SIZE

        # Move to next block
        block_m += BLOCK_SIZE

# Triton kernel for GELU
@triton.jit
def gelu_kernel(
    x, y,  # Input and output matrices
    M, N,  # Dimensions
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    num_block = tl.num_programs(axis=0)
    block_m = pid * BLOCK_SIZE
    block_n = 0

    while block_m < M:
        # Load x matrix
        x_block = tl.load(x + block_m + tl.arange(0, BLOCK_SIZE), None, mask=tl.arange(0, BLOCK_SIZE) < M - block_m)

        # Iterate over blocks
        while block_n < N:
            # Apply GELU
            y_block = 0.5 * x_block * (1 + tl.erf(x_block / tl.sqrt(2)))
            # Store result
            tl.store(y + block_m + block_n + tl.arange(0, BLOCK_SIZE), y_block, mask=tl.arange(0, BLOCK_SIZE) < N - block_n)

            # Move to next block
            block_n += BLOCK_SIZE

        # Move to next block
        block_m += BLOCK_SIZE

# Custom CUDA C++ kernel for GEMM (BF16 input, FP32 accumulator)
cpp_sources = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__global__ void gemm_kernel(
    const half* A, const half* B, float* C,
    int M, int N, int K,
    float alpha, float beta,
    int BLOCK_SIZE
) {
    int row = blockIdx.y * BLOCK_SIZE + threadIdx.y;
    int col = blockIdx.x * BLOCK_SIZE + threadIdx.x;

    float acc = 0.0f;

    for (int k = 0; k < K; k += BLOCK_SIZE) {
        float a = 0.0f;
        for (int i = 0; i < BLOCK_SIZE; ++i) {
            if (row + i < M) {
                a += __half2float(A[(row + i) * K + k + i]);
            }
        }

        float b = 0.0f;
        for (int j = 0; j < BLOCK_SIZE; ++j) {
            if (col + j < N) {
                b += __half2float(B[(col + j) * K + k + j]);
            }
        }

        acc += a * b;
    }

    if (row < M && col < N) {
        C[row * N + col] = acc * alpha + beta;
    }
}
"""

# Custom CUDA C++ kernel for Hardtanh
cpp_sources += """
__global__ void hardtanh_kernel(
    const half* x, half* y,
    int M, int N,
    float min_val, float max_val,
    int BLOCK_SIZE
) {
    int row = blockIdx.y * BLOCK_SIZE + threadIdx.y;
    int col = blockIdx.x * BLOCK_SIZE + threadIdx.x;

    if (row < M && col < N) {
        float val = __half2float(x[row * N + col]);
        val = fmaxf(fminf(val, max_val), min_val);
        y[row * N + col] = __float2half(val);
    }
}
"""

# Custom CUDA C++ kernel for GELU
cpp_sources += """
__global__ void gelu_kernel(
    const half* x, half* y,
    int M, int N,
    int BLOCK_SIZE
) {
    int row = blockIdx.y * BLOCK_SIZE + threadIdx.y;
    int col = blockIdx.x * BLOCK_SIZE + threadIdx.x;

    if (row < M && col < N) {
        float val = __half2float(x[row * N + col]);
        val = 0.5f * val * (1.0f + erf(val / sqrtf(2.0f)));
        y[row * N + col] = __float2half(val);
    }
}
"""

# Load the CUDA C++ kernels
custom_ops = load_inline(
    name="custom_ops",
    cpp_sources=cpp_sources,
    functions=["gemm_kernel", "hardtanh_kernel", "gelu_kernel"],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scaling_factor, hardtanh_min, hardtanh_max):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.scaling_factor = scaling_factor
        self.hardtanh_min = hardtanh_min
        self.hardtanh_max = hardtanh_max

    def forward(self, x):
        # Ensure input is BF16
        x = x.to(torch.bfloat16)

        # GEMM
        M = x.shape[0]
        N = self.out_features
        K = self.in_features
        strideA = K
        strideB = K
        strideC = N
        alpha = self.scaling_factor
        beta = 0.0
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE), triton.cdiv(M, BLOCK_SIZE))
        gemm_kernel[grid](x, x, x, M, N, K, strideA, strideB, strideC, alpha, beta, BLOCK_SIZE)

        # Hardtanh
        M = x.shape[0]
        N = self.out_features
        min_val = self.hardtanh_min
        max_val = self.hardtanh_max
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE), triton.cdiv(M, BLOCK_SIZE))
        hardtanh_kernel[grid](x, x, M, N, min_val, max_val, BLOCK_SIZE)

        # GELU
        M = x.shape[0]
        N = self.out_features
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE), triton.cdiv(M, BLOCK_SIZE))
        gelu_kernel[grid](x, x, M, N, BLOCK_SIZE)

        # Cast back to original dtype
        return x.to(x.dtype)