import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl

# Triton kernel for matrix multiplication
@triton.jit
def matmul_kernel(A, B, C, N, stride_A, stride_B, stride_C, BLOCK_SIZE):
    # Each thread computes a single element of the output matrix
    pid = tl.program_id(0)
    row = pid
    col = pid

    # Initialize accumulator
    acc = tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=tl.float32)

    # Compute the block of the output matrix
    for i in range(BLOCK_SIZE):
        a = tl.load(A + row * stride_A + i * stride_A, mask=i < N, other=0.0)
        for j in range(BLOCK_SIZE):
            b = tl.load(B + j * stride_B + col * stride_B, mask=j < N, other=0.0)
            acc[i, j] += tl.dot(a, b)

    # Write the block to memory
    tl.store(C + row * stride_C + col * stride_C, acc)

# Triton kernel launcher
def matmul_triton(A, B, C, N):
    # Determine the number of blocks needed
    num_blocks = (N + BLOCK_SIZE - 1) // BLOCK_SIZE
    grid = (num_blocks, num_blocks)
    matmul_kernel[grid](A, B, C, N, A.stride(0), B.stride(0), C.stride(0), BLOCK_SIZE)

# Custom CUDA C++ kernel for matrix multiplication
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <stdio.h>

__global__ void matmul_cuda(float* A, float* B, float* C, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    float acc = 0.0f;
    for (int k = 0; k < N; ++k) {
        acc += A[row * N + k] * B[k * N + col];
    }
    C[row * N + col] = acc;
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
        self.BLOCK_SIZE = 128  # Tune this based on your workload and hardware

    def forward(self, A, B):
        N = A.shape[0]
        C = torch.empty_like(A)
        if A.dtype == torch.float32:
            # Use Triton kernel for FP32
            matmul_triton(A, B, C, N)
        elif A.dtype == torch.bfloat16:
            # Convert to FP32 for Triton kernel, then back to BF16
            A_fp32 = A.to(torch.float32)
            B_fp32 = B.to(torch.float32)
            C_fp32 = torch.empty_like(A_fp32)
            matmul_triton(A_fp32, B_fp32, C_fp32, N)
            C = C_fp32.to(torch.bfloat16)
        else:
            raise ValueError(f"Unsupported data type: {A.dtype}")
        return C