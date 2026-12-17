import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for matrix multiplication
@triton.jit
def matmul_kernel(A, B, C, M, N, K, stride_am, stride_ab, stride_cm, stride_cn, dtype):
    # Define block size
    BLOCK = 64
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    # Compute the block index
    block_m = pid // (tl.num_programs(axis=1) // tl.num_programs(axis=0))
    block_n = pid % (tl.num_programs(axis=1) // tl.num_programs(axis=0))
    # Compute the block offset
    off_m = block_m * BLOCK
    off_n = block_n * BLOCK
    # Initialize accumulator
    acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
    # Load A and B
    for k in range(0, K, BLOCK):
        a = tl.load(A + off_m + k * stride_am, (BLOCK, BLOCK), boundary_check=(0, 1))
        b = tl.load(B + k * stride_ab + off_n, (BLOCK, BLOCK), boundary_check=(0, 1))
        acc += tl.dot(a, b)
    # Store the result
    tl.store(C + off_m * stride_cm + off_n, acc)

# Triton kernel for sum
@triton.jit
def sum_kernel(x, y, M, N, stride_x, stride_y, dtype):
    # Define block size
    BLOCK = 64
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    # Compute the block index
    block_m = pid // (tl.num_programs(axis=1) // tl.num_programs(axis=0))
    block_n = pid % (tl.num_programs(axis=1) // tl.num_programs(axis=0))
    # Compute the block offset
    off_m = block_m * BLOCK
    off_n = block_n * BLOCK
    # Initialize accumulator
    acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
    # Load x
    for i in range(BLOCK):
        for j in range(BLOCK):
            acc[i, j] = tl.load(x + off_m + i * stride_x + off_n + j)
    # Sum
    acc = tl.sum(acc, axis=1)
    # Store the result
    tl.store(y + off_m * stride_y + off_n, acc)

# Triton kernel for max
@triton.jit
def max_kernel(x, y, M, N, stride_x, stride_y, dtype):
    # Define block size
    BLOCK = 64
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    # Compute the block index
    block_m = pid // (tl.num_programs(axis=1) // tl.num_programs(axis=0))
    block_n = pid % (tl.num_programs(axis=1) // tl.num_programs(axis=0))
    # Compute the block offset
    off_m = block_m * BLOCK
    off_n = block_n * BLOCK
    # Initialize accumulator
    acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
    # Load x
    for i in range(BLOCK):
        for j in range(BLOCK):
            acc[i, j] = tl.load(x + off_m + i * stride_x + off_n + j)
    # Max
    acc = tl.max(acc, axis=1)
    # Store the result
    tl.store(y + off_m * stride_y + off_n, acc)

# Triton kernel for mean
@triton.jit
def mean_kernel(x, y, M, N, stride_x, stride_y, dtype):
    # Define block size
    BLOCK = 64
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    # Compute the block index
    block_m = pid // (tl.num_programs(axis=1) // tl.num_programs(axis=0))
    block_n = pid % (tl.num_programs(axis=1) // tl.num_programs(axis=0))
    # Compute the block offset
    off_m = block_m * BLOCK
    off_n = block_n * BLOCK
    # Initialize accumulator
    acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
    # Load x
    for i in range(BLOCK):
        for j in range(BLOCK):
            acc[i, j] = tl.load(x + off_m + i * stride_x + off_n + j)
    # Sum
    acc = tl.sum(acc, axis=1)
    # Divide by block size
    acc = acc / BLOCK
    # Store the result
    tl.store(y + off_m * stride_y + off_n, acc)

# Triton kernel for logsumexp
@triton.jit
def logsumexp_kernel(x, y, M, N, stride_x, stride_y, dtype):
    # Define block size
    BLOCK = 64
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    # Compute the block index
    block_m = pid // (tl.num_programs(axis=1) // tl.num_programs(axis=0))
    block_n = pid % (tl.num_programs(axis=1) // tl.num_programs(axis=0))
    # Compute the block offset
    off_m = block_m * BLOCK
    off_n = block_n * BLOCK
    # Initialize accumulator
    acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
    # Load x
    for i in range(BLOCK):
        for j in range(BLOCK):
            acc[i, j] = tl.load(x + off_m + i * stride_x + off_n + j)
    # Max
    max_val = tl.max(acc, axis=1)
    # Subtract max
    acc = acc - max_val
    # Exp
    acc = tl.exp(acc)
    # Sum
    acc = tl.sum(acc, axis=1)
    # Add max
    acc = tl.log(acc) + max_val
    # Store the result
    tl.store(y + off_m * stride_y + off_n, acc)

# Custom CUDA C++ kernel for matrix multiplication
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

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

# Custom CUDA C++ kernel for sum
cpp_sources += """
__global__ void sum_kernel(float* x, float* y, int M, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        y[row * N + col] = 0.0f;
        for (int i = 0; i < N; ++i) {
            y[row * N + col] += x[row * N + i];
        }
    }
}
"""

# Custom CUDA C++ kernel for max
cpp_sources += """
__global__ void max_kernel(float* x, float* y, int M, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        y[row * N + col] = -INFINITY;
        for (int i = 0; i < N; ++i) {
            y[row * N + col] = fmaxf(y[row * N + col], x[row * N + i]);
        }
    }
}
"""

# Custom CUDA C++ kernel for mean
cpp_sources += """
__global__ void mean_kernel(float* x, float* y, int M, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        float sum = 0.0f;
        for (int i = 0; i < N; ++i) {
            sum += x[row * N + i];
        }
        y[row * N + col] = sum / N;
    }
}
"""

# Custom CUDA C++ kernel for logsumexp
cpp_sources += """
__global__ void logsumexp_kernel(float* x, float* y, int M, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        float max_val = -INFINITY;
        for (int i = 0; i < N; ++i) {
            max_val = fmaxf(max_val, x[row * N + i]);
        }
        float sum = 0.0f;
        for (int i = 0; i < N; ++i) {
            sum += expf(x[row * N + i] - max_val);
        }
        y[row * N + col] = logf(sum) + max_val;
    }
}
"""

# Load the CUDA C++ kernels
cpp_extension = load_inline(
    name="custom_ops",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=[
        "matmul_kernel",
        "sum_kernel",
        "max_kernel",
        "mean_kernel",
        "logsumexp_kernel"
    ],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        # Matrix multiplication
        A = x
        B = torch.randn(self.in_features, self.out_features, device=x.device, dtype=x.dtype)
        C = torch.empty((x.shape[0], self.out_features), device=x.device, dtype=x.dtype)
        grid = (triton.cdiv(self.out_features, 64), triton.cdiv(x.shape[0], 64))
        matmul_kernel[grid](A, B, C, x.shape[0], self.out_features, self.in_features, A.stride(0), B.stride(0), C.stride(0), C.stride(1), x.dtype)
        
        # Sum
        D = torch.empty((x.shape[0], 1), device=x.device, dtype=x.dtype)
        grid = (triton.cdiv(x.shape[0], 64), triton.cdiv(1, 64))
        sum_kernel[grid](C, D, x.shape[0], 1, C.stride(0), D.stride(0), x.dtype)
        
        # Max
        E = torch.empty((x.shape[0], 1), device=x.device, dtype=x.dtype)
        grid = (triton.cdiv(x.shape[0], 64), triton.cdiv(1, 64))
        max_kernel[grid](D, E, x.shape[0], 1, D.stride(0), E.stride(0), x.dtype)
        
        # Mean
        F = torch.empty((x.shape[0], 1), device=x.device, dtype=x.dtype)
        grid = (triton.cdiv(x.shape[0], 64), triton.cdiv(1, 64))
        mean_kernel[grid](E, F, x.shape[0], 1, E.stride(0), F.stride(0), x.dtype)
        
        # LogSumExp
        G = torch.empty((x.shape[0], 1), device=x.device, dtype=x.dtype)
        grid = (triton.cdiv(x.shape[0], 64), triton.cdiv(1, 64))
        logsumexp_kernel[grid](F, G, x.shape[0], 1, F.stride(0), G.stride(0), x.dtype)
        
        # LogSumExp again
        H = torch.empty((x.shape[0], 1), device=x.device, dtype=x.dtype)
        grid = (triton.cdiv(x.shape[0], 64), triton.cdiv(1, 64))
        logsumexp_kernel[grid](G, H, x.shape[0], 1, G.stride(0), H.stride(0), x.dtype)
        
        return H