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
    # Compute the block's (m, n) position
    m = pid * BLOCK_SIZE
    n = 0
    # Iterate over all blocks
    while m < M:
        # Compute the block's (n, k) position
        k = 0
        while k < K:
            # Compute the block's (m, n) position
            # Load A and B blocks
            a = tl.load(A + m + k * stride_am, mask=(m + k * stride_am < A.shape[0]))
            b = tl.load(B + k + n * stride_bk, mask=(k + n * stride_bk < B.shape[0]))
            # Compute the dot product
            c = tl.dot(a, b)
            # Store the result
            tl.store(C + m + n * stride_cm, c)
            k += BLOCK_SIZE
        n += BLOCK_SIZE
        m += BLOCK_SIZE

# Triton kernel launcher
def matmul_triton(A, B, C, M, N, K, BLOCK_SIZE):
    grid = (triton.cdiv(M, BLOCK_SIZE),)
    matmul_kernel[grid](A, B, C, M, N, K, A.stride(0), A.stride(1), B.stride(0), B.stride(1), C.stride(0), C.stride(1), BLOCK_SIZE)

# Custom CUDA C++ kernel for matrix multiplication
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <stdio.h>

__global__ void matmul_cuda(float* A, float* B, float* C, int M, int N, int K) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int n = blockIdx.y * blockDim.y + threadIdx.y;
    if (m >= M || n >= N) return;
    float val = 0.0f;
    for (int k = 0; k < K; ++k) {
        val += A[m * K + k] * B[k * N + n];
    }
    C[m * N + n] = val;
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
        # BLOCK_SIZE = 128
        # matmul_triton(A, B, C, M, N, K, BLOCK_SIZE)
        
        # Use CUDA C++ kernel for matrix multiplication
        blockDim = (128, 128)
        gridDim = (triton.cdiv(M, blockDim[0]), triton.cdiv(N, blockDim[1]))
        matmul_cuda_kernel = cuda_kernel.get_function("matmul_cuda")
        matmul_cuda_kernel(
            A, B, C, 
            torch.tensor(M, device=A.device), 
            torch.tensor(N, device=A.device), 
            torch.tensor(K, device=A.device), 
            grid=gridDim, 
            block=blockDim
        )
        
        return C