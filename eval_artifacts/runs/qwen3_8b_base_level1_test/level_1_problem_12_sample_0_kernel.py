import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl

# Triton kernel for diagonal matrix multiplication
@triton.jit
def diag_matmul_kernel(A, B, C, N, M, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    cols = tl.arange(0, BLOCK_SIZE)
    rows = tl.arange(0, BLOCK_SIZE)
    
    # Load A and B
    a = tl.load(A + rows, mask=rows < N, other=0.0)
    b = tl.load(B + block_start + cols, mask=cols < M, other=0.0)
    
    # Compute C = diag(A) * B
    c = a * b
    tl.store(C + block_start + cols, c, mask=cols < M)

def diag_matmul(A, B):
    N, M = A.shape[0], B.shape[1]
    C = torch.empty((N, M), dtype=A.dtype, device=A.device)
    
    # Compute grid size
    grid = (triton.cdiv(M, 128),)
    
    # Launch kernel
    diag_matmul_kernel[grid](A, B, C, N, M, 128)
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
        return diag_matmul(A, B)