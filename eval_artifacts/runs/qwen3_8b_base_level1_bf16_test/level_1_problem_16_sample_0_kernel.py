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
        acc += A[k * M + m] * B[k * N + n];
    }
    C[n * M + m] = acc;
}
"""

# Load Triton kernel
@triton.jit
def matmul_kernel_triton(A, B, C, M, K, N):
    # Define block size
    BLOCK = 128
    pid = tl.program_id(axis=0)
    num_block_m = (M + BLOCK - 1) // BLOCK
    num_block_n = (N + BLOCK - 1) // BLOCK
    block_m = pid % num_block_m
    block_n = pid // num_block_m

    # Compute the block offset
    m_start = block_m * BLOCK
    n_start = block_n * BLOCK

    # Initialize accumulator
    acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)

    # Load A and B
    for k in range(0, K, BLOCK):
        a = tl.load(A + k * M + m_start, (BLOCK, ), mask=(m_start + BLOCK < M))
        b = tl.load(B + k * N + n_start, (BLOCK, ), mask=(n_start + BLOCK < N))
        acc += tl.dot(a, b)

    # Store result
    tl.store(C + n_start * M + m_start, acc, mask=(m_start + BLOCK < M) & (n_start + BLOCK < N))

# Custom CUDA C++ kernel for matrix multiplication
cpp_kernel_code = """
#include <cuda_fp16.h>
#include <cuda_bf16.h>

__global__ void matmul_kernel_cuda(
    const half* A,
    const half* B,
    half* C,
    int M,
    int K,
    int N
) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int n = blockIdx.y * blockDim.y + threadIdx.y;

    if (m >= M || n >= N) return;

    float acc = 0.0f;
    for (int k = 0; k < K; k++) {
        acc += __half2float(A[k * M + m]) * __half2float(B[k * N + n]);
    }
    C[n * M + m] = __float2half(acc);
}
"""

# Load CUDA C++ kernel inline
cpp_extension = load_inline(
    name="matmul_cuda",
    cpp_sources=[cpp_kernel_code],
    cuda_sources=[cpp_kernel_code],
    functions=["matmul_kernel_cuda"],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        """
        Performs matrix multiplication using a custom Triton kernel.
        """
        M, K = A.shape
        K, N = B.shape
        C = torch.empty((M, N), dtype=A.dtype, device=A.device)
        
        # Launch Triton kernel
        grid = (triton.cdiv(M, 128), triton.cdiv(N, 128))
        matmul_kernel_triton[(grid[0], grid[1])](A, B, C, M, K, N)
        
        return C