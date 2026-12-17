import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl

# Triton kernel for matrix-scalar multiplication
@triton.jit
def matmul_scalar_kernel(A, s, C, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_m = tl.num_programs(0)
    block_n = tl.num_programs(1)
    m = pid // block_n
    n = pid % block_n

    # Compute the block start and end indices
    block_start_m = m * BLOCK_SIZE
    block_end_m = tl.minimum(block_start_m + BLOCK_SIZE, M)
    block_start_n = n * BLOCK_SIZE
    block_end_n = tl.minimum(block_start_n + BLOCK_SIZE, N)

    # Load the block of A
    a = tl.load(A + block_start_m + tl.arange(0, BLOCK_SIZE)[:, None] * N + block_start_n + tl.arange(0, BLOCK_SIZE)[None, :], mask=tl.arange(0, BLOCK_SIZE)[:, None] < (block_end_m - block_start_m) * N + (block_end_n - block_start_n), other=0.0)

    # Multiply by scalar
    a = a * s

    # Store the result
    tl.store(C + block_start_m + tl.arange(0, BLOCK_SIZE)[:, None] * N + block_start_n + tl.arange(0, BLOCK_SIZE)[None, :], a)

def matmul_scalar_triton(A, s):
    M, N = A.shape
    C = torch.empty_like(A)
    grid = (triton.cdiv(M, 128), triton.cdiv(N, 128))
    matmul_scalar_kernel[grid](A, s, C, M, N, 128)
    return C

# CUDA C++ kernel for matrix-scalar multiplication
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <stdio.h>

__global__ void matmul_scalar_cuda(float* A, float s, float* C, int M, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        C[row * N + col] = A[row * N + col] * s;
    }
}
"""

# Load the CUDA C++ kernel
model_new_cuda = load_inline(
    name="model_new_cuda",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["matmul_scalar_cuda"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, A: torch.Tensor, s: float) -> torch.Tensor:
        if A.dtype == torch.float32:
            # Use Triton kernel for FP32
            return matmul_scalar_triton(A, s)
        elif A.dtype == torch.bfloat16:
            # Use CUDA C++ kernel for BF16
            # Convert to FP32 for computation, then back to BF16
            A_fp32 = A.to(torch.float32)
            C = torch.empty_like(A, dtype=torch.float32)
            model_new_cuda(matmul_scalar_cuda, (A_fp32, s, C, A.size(0), A.size(1)))
            return C.to(torch.bfloat16)
        else:
            raise ValueError(f"Unsupported data type: {A.dtype}")