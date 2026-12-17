import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for Gemm (GEMM)
@triton.jit
def gemm_kernel(A, B, C, M, N, K, strideA, strideB, strideC, alpha, beta):
    # Define block size
    BLOCK = 128
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    num_block = (M + BLOCK - 1) // BLOCK
    # Compute the row index
    row = pid * BLOCK + tl.arange(0, BLOCK)
    mask = row < M
    # Load A
    a = tl.load(A + row[:, None] * strideA + tl.arange(0, K)[None, :], mask=mask[:, None] * (tl.arange(0, K) < K), other=0.0)
    # Compute the dot product
    c = tl.zeros((BLOCK,), dtype=tl.float32)
    for k in range(0, K, BLOCK):
        b = tl.load(B + k * strideB + tl.arange(0, BLOCK)[None, :] * strideB + tl.arange(0, K)[None, :], other=0.0)
        c += tl.dot(a, b)
    # Store result
    tl.store(C + row, c, mask=mask)

# Triton kernel for Global Average Pooling
@triton.jit
def global_avg_pool_kernel(x, out, M, N, K, strideX, strideOut):
    # Define block size
    BLOCK = 128
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    num_block = (K + BLOCK - 1) // BLOCK
    # Compute the row index
    row = pid * BLOCK + tl.arange(0, BLOCK)
    mask = row < K
    # Load x
    x_val = tl.load(x + row[:, None] * strideX + tl.arange(0, N)[None, :], mask=mask[:, None] * (tl.arange(0, N) < N), other=0.0)
    # Compute average
    avg = tl.sum(x_val, axis=1) / N
    # Store result
    tl.store(out + row, avg, mask=mask)

# Triton kernel for LogSumExp
@triton.jit
def logsumexp_kernel(x, out, M, N, K, strideX, strideOut):
    # Define block size
    BLOCK = 128
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    num_block = (K + BLOCK - 1) // BLOCK
    # Compute the row index
    row = pid * BLOCK + tl.arange(0, BLOCK)
    mask = row < K
    # Load x
    x_val = tl.load(x + row[:, None] * strideX + tl.arange(0, N)[None, :], mask=mask[:, None] * (tl.arange(0, N) < N), other=0.0)
    # Compute max
    max_val = tl.max(x_val, axis=1)
    # Compute logsumexp
    log_sum = tl.log(tl.sum(tl.exp(x_val - max_val[:, None]), axis=1))
    # Store result
    tl.store(out + row, log_sum + max_val, mask=mask)

# Triton kernel for GELU
@triton.jit
def gelu_kernel(x, out, M, N, K, strideX, strideOut):
    # Define block size
    BLOCK = 128
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    num_block = (K + BLOCK - 1) // BLOCK
    # Compute the row index
    row = pid * BLOCK + tl.arange(0, BLOCK)
    mask = row < K
    # Load x
    x_val = tl.load(x + row[:, None] * strideX + tl.arange(0, N)[None, :], mask=mask[:, None] * (tl.arange(0, N) < N), other=0.0)
    # Compute GELU
    x_val = x_val * (1.0 + tl.erf(x_val / tl.sqrt(2.0)))
    # Store result
    tl.store(out + row, x_val, mask=mask)

# Triton kernel for Residual Add
@triton.jit
def residual_add_kernel(x, y, out, M, N, K, strideX, strideY, strideOut):
    # Define block size
    BLOCK = 128
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    num_block = (K + BLOCK - 1) // BLOCK
    # Compute the row index
    row = pid * BLOCK + tl.arange(0, BLOCK)
    mask = row < K
    # Load x and y
    x_val = tl.load(x + row[:, None] * strideX + tl.arange(0, N)[None, :], mask=mask[:, None] * (tl.arange(0, N) < N), other=0.0)
    y_val = tl.load(y + row[:, None] * strideY + tl.arange(0, N)[None, :], mask=mask[:, None] * (tl.arange(0, N) < N), other=0.0)
    # Compute add
    out_val = x_val + y_val
    # Store result
    tl.store(out + row, out_val, mask=mask)

# Custom CUDA C++ kernel for Gemm (GEMM)
cpp_sources = """
#include <cuda_runtime.h>
#include <math_constants.h>

__global__ void gemm_kernel(float* A, float* B, float* C, int M, int N, int K, int strideA, int strideB, int strideC, float alpha, float beta) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;
    float c = 0.0f;
    for (int k = 0; k < K; k++) {
        float a = A[row * strideA + k];
        float b = B[k * strideB + row];
        c += a * b;
    }
    C[row * strideC] = c;
}
"""

# Custom CUDA C++ kernel for Global Average Pooling
cpp_sources += """
__global__ void global_avg_pool_kernel(float* x, float* out, int M, int N, int K, int strideX, int strideOut) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= K) return;
    float sum = 0.0f;
    for (int i = 0; i < N; i++) {
        sum += x[row * strideX + i];
    }
    out[row * strideOut] = sum / (float)N;
}
"""

# Custom CUDA C++ kernel for LogSumExp
cpp_sources += """
__global__ void logsumexp_kernel(float* x, float* out, int M, int N, int K, int strideX, int strideOut) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= K) return;
    float max_val = -INFINITY;
    for (int i = 0; i < N; i++) {
        max_val = fmaxf(max_val, x[row * strideX + i]);
    }
    float sum = 0.0f;
    for (int i = 0; i < N; i++) {
        sum += expf(x[row * strideX + i] - max_val);
    }
    out[row * strideOut] = logf(sum) + max_val;
}
"""

# Custom CUDA C++ kernel for GELU
cpp_sources += """
__global__ void gelu_kernel(float* x, float* out, int M, int N, int K, int strideX, int strideOut) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= K) return;
    float x_val = x[row * strideX];
    float x_val_scaled = x_val / sqrtf(2.0f);
    float erf_val = erff(x_val_scaled);
    out[row * strideOut] = x_val * (1.0f + erf_val) / 2.0f;
}
"""

# Custom CUDA C++ kernel for Residual Add
cpp_sources += """
__global__ void residual_add_kernel(float* x, float* y, float* out, int M, int N, int K, int strideX, int strideY, int strideOut) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= K) return;
    float x_val = x[row * strideX];
    float y_val = y[row * strideY];
    out[row * strideOut] = x_val + y_val;
}
"""

# Load the CUDA C++ kernels
custom_kernels = load_inline(
    name="custom_kernels",
    cpp_sources=cpp_sources,
    functions=[
        "gemm_kernel",
        "global_avg_pool_kernel",
        "logsumexp_kernel",
        "gelu_kernel",
        "residual_add_kernel"
    ]
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias = bias
        self.subtract = nn.Parameter(torch.randn(out_features))
        self.register_buffer("bias", torch.randn(out_features) if bias else None)

    def forward(self, x):
        # Gemm
        M, N = x.shape
        K = self.in_features
        out_shape = (M, self.out_features)
        x = x.contiguous()
        x_gemm = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        custom_kernels.gemm_kernel(
            x, x_gemm, x_gemm, M, self.out_features, K, x.stride(0), x.stride(1), x_gemm.stride(0), 1.0, 0.0
        )

        # Subtract
        x = x_gemm - self.subtract

        # GlobalAvgPool
        x = x.contiguous()
        x_gavg = torch.empty((M, 1, self.out_features), dtype=x.dtype, device=x.device)
        custom_kernels.global_avg_pool_kernel(
            x, x_gavg, M, self.out_features, x.shape[1], x.stride(0), x_gavg.stride(0)
        )

        # LogSumExp
        x = x_gavg.contiguous()
        x_lse = torch.empty((M, 1, self.out_features), dtype=x.dtype, device=x.device)
        custom_kernels.logsumexp_kernel(
            x, x_lse, M, self.out_features, x.shape[1], x.stride(0), x_lse.stride(0)
        )

        # GELU
        x = x_lse.contiguous()
        x_gelu = torch.empty((M, 1, self.out_features), dtype=x.dtype, device=x.device)
        custom_kernels.gelu_kernel(
            x, x_gelu, M, self.out_features, x.shape[1], x.stride(0), x_gelu.stride(0)
        )

        # ResidualAdd
        x = x_gelu.contiguous()
        x_res = torch.empty((M, in_features), dtype=x.dtype, device=x.device)
        custom_kernels.residual_add_kernel(
            x, x, x_res, M, self.out_features, x.shape[1], x.stride(0), x.stride(0), x_res.stride(0)
        )

        return x_res