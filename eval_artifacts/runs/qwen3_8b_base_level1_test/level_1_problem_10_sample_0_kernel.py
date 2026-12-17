import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl

# Triton kernel for 3D tensor-matrix multiplication
@triton.jit
def matmul_kernel(A, B, C, N, M, K, L, stride_A, stride_B, stride_C, BLOCK_SIZE: tl.constexpr):
    # Compute the 3D tensor-matrix multiplication
    # A: (N, M, K), B: (K, L), C: (N, M, L)
    # Each thread computes one element of C
    pid = tl.program_id(0)
    n = pid // (M * L)
    m = (pid // L) % M
    l = pid % L

    # Initialize accumulator
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    # Iterate over K
    for k in range(0, K, BLOCK_SIZE):
        a = tl.load(A + n * stride_A + m * stride_A + k * stride_A, (BLOCK_SIZE,), boundary_check="none")
        b = tl.load(B + k * stride_B + l * stride_B, (BLOCK_SIZE,), boundary_check="none")
        acc += tl.dot(a, b)

    # Write result
    tl.store(C + n * stride_C + m * stride_C + l * stride_C, acc)

# Triton kernel launcher
def matmul_triton(A, B, C, N, M, K, L, dtype):
    # Ensure the output is of the correct dtype
    C = C.to(dtype)
    # Compute grid size
    grid = (N * M * L,)
    # Launch kernel
    matmul_kernel[grid](A, B, C, N, M, K, L, A.stride(0), A.stride(1), A.stride(2), 128)

# CUDA C++ kernel for 3D tensor-matrix multiplication
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <stdio.h>

__global__ void matmul_cuda(float* A, float* B, float* C, int N, int M, int K, int L) {
    int n = blockIdx.x / (M * L);
    int m = (blockIdx.x / L) % M;
    int l = blockIdx.x % L;

    float acc = 0.0f;
    for (int k = 0; k < K; k++) {
        acc += A[n * M * K + m * K + k] * B[k * L + l];
    }
    C[n * M * L + m * L + l] = acc;
}
"""

# Load the CUDA C++ kernel
cuda_kernel = load_inline(
    name="matmul_cuda",
    cpp_sources=cpp_sources,
    functions=["matmul_cuda"],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, A, B):
        # Ensure input types are correct
        N, M, K = A.shape
        _, L = B.shape
        # Allocate output tensor
        C = torch.empty((N, M, L), dtype=A.dtype, device=A.device)
        # Choose the best kernel based on device
        if A.device.type == "cuda":
            # Launch CUDA kernel
            grid_size = (N * M * L,)
            cuda_kernel.launch(grid=grid_size, args=(A.data_ptr(), B.data_ptr(), C.data_ptr(), N, M, K, L))
        else:
            # Use Triton kernel for CPU (not optimized, but for completeness)
            matmul_triton(A, B, C, N, M, K, L, A.dtype)
        return C