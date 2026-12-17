import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl

# Triton kernel for diagonal matrix multiplication
@triton.jit
def diag_matmul_kernel(A, B, C, n, m, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_n = pid * BLOCK_SIZE
    block_m = 0
    offs_n = tl.arange(0, BLOCK_SIZE)
    offs_m = tl.arange(0, BLOCK_SIZE)
    mask_n = offs_n < n
    mask_m = offs_m < m

    # Load B
    B_block = tl.load(B + block_m + offs_m, mask=mask_m)
    # Load A
    A_block = tl.load(A + block_n + offs_n, mask=mask_n)
    # Compute C = A * B
    C_block = A_block * B_block
    # Store C
    tl.store(C + block_n + offs_n + block_m * n, C_block, mask=mask_n & mask_m)

def diag_matmul(A, B):
    n, m = A.shape[0], B.shape[1]
    C = torch.empty((n, m), dtype=A.dtype, device=A.device)
    num_blocks = (n + BLOCK_SIZE - 1) // BLOCK_SIZE
    grid = (num_blocks,)
    diag_matmul_kernel[grid](A, B, C, n, m, BLOCK_SIZE)
    return C

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, A, B):
        """
        Performs the matrix multiplication.

        Args:
            A (torch.Tensor): A 1D tensor representing the diagonal of the diagonal matrix. Shape: (N,).
            B (torch.Tensor): A 2D tensor representing the second matrix. Shape: (N, M).

        Returns:
            torch.Tensor: The result of the matrix multiplication. Shape: (N, M).
        """
        # Ensure A and B are on the same device and dtype
        if A.device != B.device:
            A = A.to(B.device)
        if A.dtype != B.dtype:
            A = A.to(B.dtype)
        return diag_matmul(A, B)