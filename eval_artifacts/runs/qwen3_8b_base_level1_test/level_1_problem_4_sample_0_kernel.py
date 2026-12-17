import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for matrix-vector multiplication
@triton.jit
def matmul_kernel(A, B, C, M, K, N, stride_am, stride_ab, stride_cm, stride_cn, BLOCK_SIZE: tl.constexpr):
    # Compute the position within the block
    pid = tl.program_id(axis=0)
    block_m = pid * BLOCK_SIZE
    block_n = 0
    # Each block computes a portion of the output matrix
    offs_m = tl.arange(0, BLOCK_SIZE)
    offs_n = tl.arange(0, BLOCK_SIZE)
    # Compute the block's range in the output matrix
    m_start = block_m + offs_m
    n_start = block_n + offs_n
    # Initialize the accumulator
    acc = tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=tl.float32)
    # Iterate over the columns of A and rows of B
    for k in range(0, K, BLOCK_SIZE):
        a = tl.load(A + m_start * stride_am + k * stride_ab, mask=offs_m < K - k, other=0.0)
        b = tl.load(B + k * stride_ab + n_start * stride_ab, mask=offs_n < K - k, other=0.0)
        acc += tl.dot(a, b)
    # Write the result to the output matrix
    tl.store(C + m_start * stride_cm + n_start * stride_cn, acc)

# Custom CUDA C++ kernel for matrix-vector multiplication
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <stdio.h>

__global__ void matmul_kernel(float* A, float* B, float* C, int M, int K, int N) {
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
matmul_cuda = load_inline(
    name="matmul_cuda",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["matmul_kernel"],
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
        
        # Use Triton kernel
        # BLOCK_SIZE = 128
        # grid = (M + BLOCK_SIZE - 1) // BLOCK_SIZE, (N + BLOCK_SIZE - 1) // BLOCK_SIZE
        # matmul_kernel[(M + BLOCK_SIZE - 1) // BLOCK_SIZE, (N + BLOCK_SIZE - 1) // BLOCK_SIZE](
        #     A, B, C, M, K, N, A.stride(0), A.stride(1), C.stride(0), C.stride(1), BLOCK_SIZE)
        
        # Use CUDA C++ kernel
        # Launch grid size
        threads_per_block = (128, 128)
        blocks_per_grid_x = (M + threads_per_block[0] - 1) // threads_per_block[0]
        blocks_per_grid_y = (N + threads_per_block[1] - 1) // threads_per_block[1]
        matmul_cuda.launch(
            grid=(blocks_per_grid_x, blocks_per_grid_y),
            block=threads_per_block,
            args=(A.data_ptr(), B.data_ptr(), C.data_ptr(), M, K, N)
        )
        return C