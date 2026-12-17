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
    num_block = (M + BLOCK - 1) // BLOCK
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

# Triton kernel for LogSumExp
@triton.jit
def logsumexp_kernel(x, out, M, N, strideX, strideOut):
    # Define block size
    BLOCK = 128
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    num_block = (M + BLOCK - 1) // BLOCK
    # Compute the row and column indices
    row = pid * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, BLOCK)
    # Load x
    x = x + row * strideX + col * strideX
    # Compute max and sum
    max_val = tl.max(x, axis=1)
    sum_val = tl.sum(tl.exp(x - max_val[:, None]), axis=1)
    # Compute logsumexp
    out = out + row * strideOut + col * strideOut
    out = tl.log(sum_val[:, None]) + max_val[:, None]
    # Store the result
    tl.store(out, out, mask=row < M, mask=col < N)

# Triton kernel for LeakyReLU
@triton.jit
def leaky_relu_kernel(x, out, M, N, strideX, strideOut, negative_slope):
    # Define block size
    BLOCK = 128
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    num_block = (M + BLOCK - 1) // BLOCK
    # Compute the row and column indices
    row = pid * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, BLOCK)
    # Load x
    x = x + row * strideX + col * strideX
    # Compute LeakyReLU
    out = out + row * strideOut + col * strideOut
    out = tl.where(x > 0, x, x * negative_slope)
    # Store the result
    tl.store(out, out, mask=row < M, mask=col < N)

# Triton kernel for GELU
@triton.jit
def gelu_kernel(x, out, M, N, strideX, strideOut):
    # Define block size
    BLOCK = 128
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    num_block = (M + BLOCK - 1) // BLOCK
    # Compute the row and column indices
    row = pid * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, BLOCK)
    # Load x
    x = x + row * strideX + col * strideX
    # Compute GELU
    out = out + row * strideOut + col * strideOut
    out = 0.5 * x * (1 + tl.erf(x / tl.sqrt(2)))
    # Store the result
    tl.store(out, out, mask=row < M, mask=col < N)

# Custom CUDA C++ kernel for matrix multiplication (GEMM)
cpp_sources = """
#include <cuda_runtime.h>
#include <math_constants.h>

__global__ void gemm_kernel(float* A, float* B, float* C, int M, int N, int K, int strideA, int strideB, int strideC, float alpha, float beta) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;
    float val = 0.0f;
    for (int k = 0; k < K; ++k) {
        val += A[row * strideA + k] * B[k * strideB + col];
    }
    C[row * strideC + col] = val;
}
"""

# Custom CUDA C++ kernel for LogSumExp
cpp_sources += """
__global__ void logsumexp_kernel(float* x, float* out, int M, int N, int strideX, int strideOut) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;
    float max_val = -INFINITY;
    float sum_val = 0.0f;
    for (int k = 0; k < N; ++k) {
        float val = x[row * strideX + k * strideX + col];
        if (val > max_val) max_val = val;
    }
    for (int k = 0; k < N; ++k) {
        float val = x[row * strideX + k * strideX + col];
        sum_val += expf(val - max_val);
    }
    out[row * strideOut + col] = logf(sum_val) + max_val;
}
"""

# Custom CUDA C++ kernel for LeakyReLU
cpp_sources += """
__global__ void leaky_relu_kernel(float* x, float* out, int M, int N, int strideX, int strideOut, float negative_slope) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;
    float val = x[row * strideX + col];
    out[row * strideOut + col] = (val > 0) ? val : val * negative_slope;
}
"""

# Custom CUDA C++ kernel for GELU
cpp_sources += """
__global__ void gelu_kernel(float* x, float* out, int M, int N, int strideX, int strideOut) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;
    float val = x[row * strideX + col];
    out[row * strideOut + col] = 0.5f * val * (1.0f + erf(val / sqrtf(2.0f)));
}
"""

# Load the CUDA C++ kernels
custom_ops = load_inline(
    name="custom_ops",
    cpp_sources=cpp_sources,
    functions=[
        "gemm_kernel",
        "logsumexp_kernel",
        "leaky_relu_kernel",
        "gelu_kernel"
    ],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias = bias

    def forward(self, x):
        # Gemm
        M, K = x.shape
        N = self.out_features
        A = x.contiguous()
        B = torch.randn(N, K, device=x.device, dtype=x.dtype)
        C = torch.zeros(M, N, device=x.device, dtype=x.dtype)
        grid = (M + 127) // 128, (N + 127) // 128
        gemm_kernel[grid](A, B, C, M, N, K, A.stride(0), B.stride(0), C.stride(0), 1.0, 0.0)
        x = C

        # LogSumExp
        M, N = x.shape
        x = x.contiguous()
        out = torch.zeros(M, N, device=x.device, dtype=x.dtype)
        grid = (M + 127) // 128, (N + 127) // 128
        logsumexp_kernel[grid](x, out, M, N, x.stride(0), out.stride(0))
        x = out

        # LeakyReLU
        M, N = x.shape
        x = x.contiguous()
        out = torch.zeros(M, N, device=x.device, dtype=x.dtype)
        grid = (M + 127) // 128, (N + 127) // 128
        leaky_relu_kernel[grid](x, out, M, N, x.stride(0), out.stride(0), 0.01)
        x = out

        # LeakyReLU
        M, N = x.shape
        x = x.contiguous()
        out = torch.zeros(M, N, device=x.device, dtype=x.dtype)
        grid = (M + 127) // 128, (N + 127) // 128
        leaky_relu_kernel[grid](x, out, M, N, x.stride(0), out.stride(0), 0.01)
        x = out

        # GELU
        M, N = x.shape
        x = x.contiguous()
        out = torch.zeros(M, N, device=x.device, dtype=x.dtype)
        grid = (M + 127) // 128, (N + 127) // 128
        gelu_kernel[grid](x, out, M, N, x.stride(0), out.stride(0))
        x = out

        # GELU
        M, N = x.shape
        x = x.contiguous()
        out = torch.zeros(M, N, device=x.device, dtype=x.dtype)
        grid = (M + 127) // 128, (N + 127) // 128
        gelu_kernel[grid](x, out, M, N, x.stride(0), out.stride(0))
        x = out

        return x