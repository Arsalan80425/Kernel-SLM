import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for GEMM (General Matrix Multiply)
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
    A = A + (row[:, None] * strideA[0] + col[None, :] * strideA[1])
    B = B + (row[:, None] * strideB[0] + col[None, :] * strideB[1])
    # Compute the product
    C = C + (row[:, None] * strideC[0] + col[None, :] * strideC[1])
    C = tl.load(C)
    for i in range(K // BLOCK):
        a = tl.load(A + i * BLOCK)
        b = tl.load(B + i * BLOCK)
        C += tl.dot(a, b, alpha=alpha)
    # Store the result
    tl.store(C, C, mask=(row < M) & (col < N))

# Triton kernel for Leaky ReLU
@triton.jit
def leaky_relu_kernel(x, y, N, negative_slope):
    pid = tl.program_id(axis=0)
    row = pid * tl.num_programs(axis=0) + tl.arange(0, tl.num_programs(axis=0))
    col = tl.arange(0, tl.num_programs(axis=0))
    x = x + (row[:, None] * stride_x[0] + col[None, :] * stride_x[1])
    y = y + (row[:, None] * stride_y[0] + col[None, :] * stride_y[1])
    mask = x >= 0
    y = tl.where(mask, x, x * negative_slope)
    tl.store(y, y)

# Custom CUDA C++ kernel for GEMM and Leaky ReLU
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_profiler_api.h>

__global__ void gemm_kernel(float* A, float* B, float* C, int M, int N, int K, int strideA, int strideB, int strideC, float alpha, float beta) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;
    float val = 0.0f;
    for (int k = 0; k < K; ++k) {
        val += A[row * strideA + k] * B[k * strideB + col];
    }
    C[row * strideC + col] = val * alpha + beta * C[row * strideC + col];
}

__global__ void leaky_relu_kernel(float* x, float* y, int N, float negative_slope) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    y[i] = (x[i] >= 0) ? x[i] : x[i] * negative_slope;
}
"""

# Load the CUDA C++ kernel
cuda_kernel = load_inline(
    name="custom_kernel",
    cpp_sources=cpp_sources,
    functions=["gemm_kernel", "leaky_relu_kernel"],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, multiplier, negative_slope):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.multiplier = multiplier
        self.negative_slope = negative_slope

    def forward(self, x):
        # GEMM: A (batch, in_features) @ W (in_features, out_features) = (batch, out_features)
        batch_size = x.shape[0]
        # Allocate output
        output = torch.empty((batch_size, self.out_features), device=x.device, dtype=x.dtype)
        # Launch GEMM kernel
        grid = (triton.cdiv(self.out_features, 128), triton.cdiv(self.in_features, 128))
        gemm_kernel[grid](x, self.weight, output, self.in_features, self.out_features, batch_size, 
                          x.stride(0), self.weight.stride(0), output.stride(0), self.multiplier, 1.0)
        # Leaky ReLU
        leaky_relu_kernel[triton.cdiv(self.out_features, 128), (self.out_features + 127) // 128](output, output, self.out_features, self.negative_slope)
        return output