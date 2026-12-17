import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for matrix multiplication (GEMM)
@triton.jit
def gemm_kernel(A, B, C, M, N, K, strideA, strideB, strideC, alpha, beta):
    # Each thread computes one element of the output matrix C
    # We use a 128-element block size for better performance
    BLOCK = 128
    # Compute the position in the matrix C
    pid = tl.program_id(axis=0)
    num_block = tl.num_programs(axis=0)
    # Compute the row and column indices
    row = pid * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, BLOCK)
    # Load A and B
    A = A + row * strideA
    B = B + col * strideB
    # Compute the dot product
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for k in range(0, K, BLOCK):
        a = tl.load(A + k, mask=row < M, other=0.0)
        b = tl.load(B + k, mask=col < N, other=0.0)
        acc += tl.dot(a, b)
    # Store the result
    C = C + row * strideC
    tl.store(C, acc, mask=row < M)

# Triton kernel for sigmoid activation
@triton.jit
def sigmoid_kernel(x, y, M, N):
    # Each thread computes one element of the output matrix y
    pid = tl.program_id(axis=0)
    num_block = tl.num_programs(axis=0)
    # Compute the row and column indices
    row = pid * tl.num_programs(axis=1) + tl.arange(0, tl.num_programs(axis=1))
    col = tl.arange(0, tl.num_programs(axis=1))
    # Compute the sigmoid
    x = x + row * tl.num_programs(axis=1) + col
    y = y + row * tl.num_programs(axis=1) + col
    tl.store(y, tl.sigmoid(tl.load(x)), mask=row < M)

# Triton kernel for log-sum-exp (LSE) over features
@triton.jit
def lse_kernel(x, y, M, N):
    # Each thread computes one element of the output matrix y
    pid = tl.program_id(axis=0)
    num_block = tl.num_programs(axis=0)
    # Compute the row and column indices
    row = pid * tl.num_programs(axis=1) + tl.arange(0, tl.num_programs(axis=1))
    col = tl.arange(0, tl.num_programs(axis=1))
    # Compute the LSE
    x = x + row * tl.num_programs(axis=1) + col
    y = y + row * tl.num_programs(axis=1) + col
    max_val = tl.max(x, axis=1)
    exp_vals = tl.exp(x - max_val[:, None])
    sum_exp = tl.sum(exp_vals, axis=1)
    tl.store(y, max_val + tl.log(sum_exp), mask=row < M)

# Custom CUDA C++ kernel for matrix multiplication (GEMM)
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void gemm_kernel(float* A, float* B, float* C, int M, int N, int K, int strideA, int strideB, int strideC, float alpha, float beta) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;
    float acc = 0.0f;
    for (int k = 0; k < K; k++) {
        acc += A[row * strideA + k] * B[col * strideB + k];
    }
    C[row * strideC + col] = alpha * acc + beta * C[row * strideC + col];
}
"""

# Custom CUDA C++ kernel for sigmoid activation
cpp_sources += """
__global__ void sigmoid_kernel(float* x, float* y, int M, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;
    y[row * N + col] = 1.0f / (1.0f + exp(-x[row * N + col]));
}
"""

# Custom CUDA C++ kernel for log-sum-exp (LSE) over features
cpp_sources += """
__global__ void lse_kernel(float* x, float* y, int M, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;
    float max_val = -INFINITY;
    float sum_exp = 0.0f;
    for (int i = 0; i < N; i++) {
        max_val = fmaxf(max_val, x[row * N + i]);
        sum_exp += expf(x[row * N + i] - max_val);
    }
    y[row] = max_val + logf(sum_exp);
}
"""

# Load the CUDA C++ kernels
load_inline(
    name="custom_kernels",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["gemm_kernel", "sigmoid_kernel", "lse_kernel"],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

    def forward(self, x):
        # First linear layer (GEMM)
        A = torch.randn(self.input_size, self.hidden_size, device=x.device, dtype=x.dtype)
        B = torch.randn(self.hidden_size, self.input_size, device=x.device, dtype=x.dtype)
        C = torch.zeros(self.hidden_size, self.input_size, device=x.device, dtype=x.dtype)
        # Launch GEMM kernel
        grid = (triton.cdiv(self.hidden_size, 128), triton.cdiv(self.input_size, 128))
        gemm_kernel[grid](A, B, C, self.hidden_size, self.input_size, self.input_size, A.stride(0), B.stride(0), C.stride(0), 1.0, 0.0)
        x = C
        # Sigmoid activation
        x = x.to(torch.float32)
        y = torch.empty_like(x)
        # Launch sigmoid kernel
        grid = (triton.cdiv(self.hidden_size, 128), triton.cdiv(self.input_size, 128))
        sigmoid_kernel[grid](x, y, self.hidden_size, self.input_size)
        x = y
        # Second linear layer (GEMM)
        A = torch.randn(self.hidden_size, self.output_size, device=x.device, dtype=x.dtype)
        B = torch.randn(self.output_size, self.hidden_size, device=x.device, dtype=x.dtype)
        C = torch.zeros(self.output_size, self.hidden_size, device=x.device, dtype=x.dtype)
        # Launch GEMM kernel
        grid = (triton.cdiv(self.output_size, 128), triton.cdiv(self.hidden_size, 128))
        gemm_kernel[grid](A, B, C, self.output_size, self.hidden_size, self.hidden_size, A.stride(0), B.stride(0), C.stride(0), 1.0, 0.0)
        x = C
        # Log-sum-exp over features
        x = x.to(torch.float32)
        y = torch.empty(self.output_size, device=x.device, dtype=x.dtype)
        # Launch LSE kernel
        grid = (triton.cdiv(self.output_size, 128), 1)
        lse_kernel[grid](x, y, self.output_size, self.hidden_size)
        x = y
        return x