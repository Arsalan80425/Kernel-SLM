import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for matrix multiplication
@triton.jit
def matmul_kernel(A, B, C, N, stride_A, stride_B, stride_C, BLOCK_SIZE: tl.constexpr):
    # Each thread computes a single element of the output matrix
    pid = tl.program_id(axis=0)
    # Compute the row and column indices of the output matrix
    row = pid
    col = tl.arange(0, BLOCK_SIZE)
    # Load the row of A and the column of B
    a = tl.load(A + row * stride_A + col, mask=col < N, other=0.0)
    b = tl.load(B + col * stride_B + row, mask=col < N, other=0.0)
    # Compute the dot product
    c = tl.dot(a, b)
    # Store the result
    tl.store(C + row * stride_C + col, c)

def matmul(A, B):
    N = A.shape[0]
    # Allocate output matrix
    C = torch.empty((N, N), dtype=A.dtype, device=A.device)
    # Launch the kernel
    grid = (N,)
    matmul_kernel[grid, (BLOCK_SIZE,)](A, B, C, N, A.stride(0), B.stride(1), C.stride(0), BLOCK_SIZE)
    return C

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return matmul(A, B)