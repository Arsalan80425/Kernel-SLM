import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for matrix multiplication
@triton.jit
def matmul_kernel(A, B, C, M, N, K, stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn, BLOCK_SIZE: tl.constexpr):
    # Each thread computes a single element of the output
    pid = tl.program_id(axis=0)
    # Compute the block's starting row and column
    row_start = pid * BLOCK_SIZE
    col_start = 0
    # Iterate over the output rows
    for row in range(row_start, row_start + BLOCK_SIZE):
        # Load the row from A
        a = tl.load(A + row * stride_am, mask=row < M, other=0.0)
        # Iterate over the columns
        for col in range(col_start, col_start + BLOCK_SIZE):
            # Compute the dot product
            acc = 0.0
            for k in range(K):
                b = tl.load(B + k * stride_bk + col, mask=k < K, other=0.0)
                acc += a[k] * b
            # Store the result
            tl.store(C + row * stride_cm + col, acc, mask=row < M and col < N)

# Custom CUDA C++ kernel for matrix multiplication
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <stdio.h>

__global__ void matmul_kernel(float* A, float* B, float* C, int M, int N, int K) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        acc += A[row * K + k] * B[k * N + threadIdx.y];
    }
    C[row * N + threadIdx.y] = acc;
}
"""

# Load the CUDA C++ kernel
matmul_cuda = load_inline(
    name="matmul_cuda",
    cpp_sources=cpp_sources,
    cuda_sources=[],
    functions=["matmul_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, A, B):
        M, K = A.shape
        K, N = B.shape
        C = torch.empty((M, N), dtype=A.dtype, device=A.device)
        
        # Triton kernel launch
        grid = (M + 128 - 1) // 128
        matmul_kernel[grid, 128](A, B, C, M, N, K, A.stride(0), A.stride(1), B.stride(0), B.stride(1), C.stride(0), C.stride(1), 128)
        
        # CUDA C++ kernel launch
        # matmul_cuda.launch(gridDim=(M + 128 - 1) // 128, blockDim=(128, 1), args=(A, B, C, M, N, K))
        
        return C