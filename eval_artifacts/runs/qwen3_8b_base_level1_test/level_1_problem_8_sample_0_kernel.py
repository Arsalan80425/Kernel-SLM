import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl

# Triton kernel for matrix multiplication
@triton.jit
def matmul_kernel(A, B, C, M, N, K, stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn, BLOCK_SIZE: tl.constexpr):
    # Each thread computes a single element of the output
    pid = tl.program_id(axis=0)
    # Compute the block's row and column indices
    block_m = pid // (triton.cdiv(N, BLOCK_SIZE))
    block_n = pid % (triton.cdiv(N, BLOCK_SIZE))
    # Compute the block's row and column offsets
    m = block_m * BLOCK_SIZE
    n = block_n * BLOCK_SIZE
    # Initialize accumulator
    acc = tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=tl.float32)
    # Iterate over the columns of A and rows of B
    for k in range(0, K, BLOCK_SIZE):
        a = tl.load(A + m + k * stride_am, None, (BLOCK_SIZE, BLOCK_SIZE))
        b = tl.load(B + k + n * stride_bk, None, (BLOCK_SIZE, BLOCK_SIZE))
        acc += tl.dot(a, b)
    # Write the result to the output
    tl.store(C + m + n * stride_cn, acc, (BLOCK_SIZE, BLOCK_SIZE))

# Triton kernel launcher
def matmul_triton(A, B, C, M, N, K, BLOCK_SIZE=128):
    # Compute grid dimensions
    grid = (triton.cdiv(N, BLOCK_SIZE),)
    # Launch the kernel
    matmul_kernel[grid](A, B, C, M, N, K, A.stride(0), A.stride(1), B.stride(0), B.stride(1), C.stride(0), C.stride(1), BLOCK_SIZE)

# Custom CUDA C++ kernel for matrix multiplication
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <stdio.h>

__global__ void matmul_cuda(float* A, float* B, float* C, int M, int N, int K) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;
    float val = 0.0f;
    for (int k = 0; k < K; ++k) {
        val += A[row * K + k] * B[k * N + col];
    }
    C[row * N + col] = val;
}
"""

# Load the CUDA C++ kernel
cuda_kernel = load_inline(
    name="matmul_cuda",
    cpp_sources=cpp_sources,
    functions=["matmul_cuda"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        M, K = A.shape
        K2, N = B.shape
        assert K == K2, "Matrix dimensions do not match"
        C = torch.empty((M, N), dtype=A.dtype, device=A.device)
        
        # Use Triton kernel for matrix multiplication
        matmul_triton(A, B, C, M, N, K)
        
        return C