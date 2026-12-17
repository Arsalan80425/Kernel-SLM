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
    A = A + (row * strideA)
    B = B + (col * strideB)
    # Compute the dot product
    C = C + (row * strideC)
    C = tl.load(C + col, mask=col < N, other=0.0)
    for i in range(K // BLOCK):
        a = tl.load(A + i * BLOCK, mask=row < M, other=0.0)
        b = tl.load(B + i * BLOCK, mask=col < K, other=0.0)
        C += tl.dot(a, b)
    # Apply alpha and beta
    C = alpha * C + beta * tl.load(C, mask=col < N, other=0.0)
    # Store the result
    tl.store(C, C, mask=col < N)

# Triton kernel for Hardtanh
@triton.jit
def hardtanh_kernel(x, out, min_val, max_val, M, N, strideX, strideOut):
    # Define the block size
    BLOCK = 128
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    # Compute the row and column indices
    row = pid * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, BLOCK)
    # Load x
    x = x + (row * strideX)
    out = out + (row * strideOut)
    # Compute the element-wise operation
    x_val = tl.load(x + col, mask=col < N, other=0.0)
    out_val = tl.where(x_val < min_val, min_val, x_val)
    out_val = tl.where(x_val > max_val, max_val, out_val)
    # Store the result
    tl.store(out + col, out_val, mask=col < N)

# Triton kernel for GELU
@triton.jit
def gelu_kernel(x, out, M, N, strideX, strideOut):
    # Define the block size
    BLOCK = 128
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    # Compute the row and column indices
    row = pid * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, BLOCK)
    # Load x
    x = x + (row * strideX)
    out = out + (row * strideOut)
    # Compute the element-wise operation
    x_val = tl.load(x + col, mask=col < N, other=0.0)
    out_val = 0.5 * x_val * (1 + tl.erf(x_val / tl.sqrt(2)))
    # Store the result
    tl.store(out + col, out_val, mask=col < N)

# Custom CUDA C++ kernel for GEMM (Matrix Multiplication)
cpp_sources = """
#include <cuda_runtime.h>
#include <math_constants.h>

__global__ void gemm_kernel(float* A, float* B, float* C, int M, int N, int K, int strideA, int strideB, int strideC, float alpha, float beta) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;
    float val = 0.0f;
    for (int i = 0; i < K; ++i) {
        val += A[row * strideA + i] * B[i * strideB + col];
    }
    C[row * strideC + col] = alpha * val + beta * C[row * strideC + col];
}
"""

# Custom CUDA C++ kernel for Hardtanh
cpp_sources += """
__global__ void hardtanh_kernel(float* x, float* out, float min_val, float max_val, int M, int N, int strideX, int strideOut) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;
    float val = x[row * strideX + col];
    val = fmaxf(fminf(val, max_val), min_val);
    out[row * strideOut + col] = val;
}
"""

# Custom CUDA C++ kernel for GELU
cpp_sources += """
__global__ void gelu_kernel(float* x, float* out, int M, int N, int strideX, int strideOut) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;
    float val = x[row * strideX + col];
    float erf_val = erff(val / sqrtf(2.0f));
    out[row * strideOut + col] = 0.5f * val * (1.0f + erf_val);
}
"""

# Load the CUDA C++ kernels
load_inline(
    name="custom_kernels",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["gemm_kernel", "hardtanh_kernel", "gelu_kernel"],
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
        # GEMM
        M, K = x.shape
        N = self.out_features
        A = x.contiguous()
        B = torch.randn(K, N, device=x.device, dtype=x.dtype)
        C = torch.zeros(M, N, device=x.device, dtype=x.dtype)
        gemm_kernel[(M + 128 - 1) // 128, (N + 128 - 1) // 128](
            A, B, C, M, N, K, A.stride(0), B.stride(0), C.stride(0), self.scaling_factor, 1.0
        )
        # Hardtanh
        out = torch.empty_like(C)
        hardtanh_kernel[(M + 128 - 1) // 128, (N + 128 - 1) // 128](
            C, out, self.hardtanh_min, self.hardtanh_max, M, N, C.stride(0), out.stride(0)
        )
        # GELU
        gelu_kernel[(M + 128 - 1) // 128, (N + 128 - 1) // 128](
            out, out, M, N, out.stride(0), out.stride(0)
        )
        return out