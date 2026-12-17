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
    int N,
    int stride_A,
    int stride_B,
    int stride_C
) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int n = blockIdx.y * blockDim.y + threadIdx.y;

    if (m >= M || n >= N) return;

    scalar_t acc = 0;
    for (int k = 0; k < K; k++) {
        scalar_t a = A[m * stride_A + k];
        scalar_t b = B[k * stride_B + n];
        acc += a * b;
    }
    C[m * stride_C + n] = acc;
}
"""

# Load Triton kernel
@triton.jit
def matmul_kernel_triton(A, B, C, M, K, N, stride_A, stride_B, stride_C):
    pid = tl.program_id(axis=0)
    num_block_m = tl.cdiv(M, tl.num_programs(axis=0))
    m = pid * tl.num_programs(axis=0) + tl.program_id(axis=1)
    n = tl.program_id(axis=2)

    if m >= M or n >= N:
        return

    acc = tl.zeros((n,), dtype=tl.float32)
    for k in range(K):
        a = tl.load(A + m * stride_A + k)
        b = tl.load(B + k * stride_B + n)
        acc += a * b
    tl.store(C + m * stride_C + n, acc)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        M, K = A.shape
        K2, N = B.shape
        assert K == K2, "Incompatible dimensions for matrix multiplication"
        
        # Allocate output
        C = torch.empty((M, N), dtype=A.dtype, device=A.device)
        
        # Launch Triton kernel
        grid = (triton.cdiv(M, 128), triton.cdiv(N, 128), 1)
        matmul_kernel_triton[grid](A, B, C, M, K, N, A.stride(0), B.stride(0), C.stride(0))
        
        return C