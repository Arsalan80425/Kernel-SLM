import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for matrix multiplication
triton_kernel_code = """
#include <cuda_fp16.h>
#include <cuda_bf16.h>

template <typename scalar_t>
__global__ void matmul_kernel(
    const scalar_t* A,
    const scalar_t* B,
    scalar_t* C,
    int M,
    int K,
    int N
) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int n = blockIdx.y * blockDim.y + threadIdx.y;

    if (m >= M || n >= N) return;

    scalar_t acc = 0;
    for (int k = 0; k < K; k++) {
        acc += A[m * K + k] * B[k * N + n];
    }
    C[m * N + n] = acc;
}
"""

# Load Triton kernel
@triton.jit
def matmul_kernel_triton(A, B, C, M, K, N):
    # Define block size
    BLOCK_SIZE = 128
    pid = tl.program_id(axis=0)
    num_block_m = (M + BLOCK_SIZE - 1) // BLOCK_SIZE
    num_block_n = (N + BLOCK_SIZE - 1) // BLOCK_SIZE
    block_m = pid % num_block_m
    block_n = pid // num_block_m

    # Compute the block's row and column indices
    m = block_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    n = block_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # Load A and B
    a = tl.load(A + m[:, None] * K + n[None, :], (BLOCK_SIZE, BLOCK_SIZE), boundary_check=(0, 1))
    b = tl.load(B + n[:, None] * K + m[None, :], (BLOCK_SIZE, BLOCK_SIZE), boundary_check=(0, 1))

    # Compute C
    c = tl.dot(a, b)
    tl.store(C + m[:, None] * N + n[None, :], c)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        M, K = A.shape
        _, N = B.shape
        C = torch.empty((M, N), dtype=A.dtype, device=A.device)
        
        # Launch Triton kernel
        grid = (triton.cdiv(M, 128), triton.cdiv(N, 128))
        matmul_kernel_triton[grid](A, B, C, M, K, N)
        
        return C