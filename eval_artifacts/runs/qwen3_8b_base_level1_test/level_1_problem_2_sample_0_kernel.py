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
                # Load the elements from B
                b = tl.load(B + k * stride_bk + col, mask=k < K, other=0.0)
                acc += a[k] * b
            # Store the result in C
            tl.store(C + row * stride_cm + col, acc, mask=row < M and col < N)

# Triton kernel launcher
def matmul_triton(A, B, C, M, N, K, BLOCK_SIZE=128):
    # Compute grid size
    grid = (triton.cdiv(M, BLOCK_SIZE),)
    # Launch the kernel
    matmul_kernel[grid](A, B, C, M, N, K, A.stride(0), A.stride(1), B.stride(0), B.stride(1), C.stride(0), C.stride(1), BLOCK_SIZE)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        M, K = A.shape
        K, N = B.shape
        C = torch.empty((M, N), dtype=A.dtype, device=A.device)
        matmul_triton(A, B, C, M, N, K)
        return C