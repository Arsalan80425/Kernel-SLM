import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl

# Triton kernel for matrix-scalar multiplication
@triton.jit
def matmul_scalar_kernel(A, s, C, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_m = tl.num_programs(axis=0)
    block_n = tl.num_programs(axis=1)
    row = pid // block_n
    col = pid % block_n

    # Load a block of A
    a = tl.load(A + row * N + col, mask=col < N, other=0.0)
    # Multiply by scalar
    c = a * s
    # Store result
    tl.store(C + row * N + col, c)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, A: torch.Tensor, s: float) -> torch.Tensor:
        # Ensure input is BF16
        if A.dtype != torch.bfloat16:
            A = A.to(torch.bfloat16)
        
        # Allocate output
        C = torch.empty_like(A)
        
        # Launch Triton kernel
        grid = (A.shape[0] * A.shape[1], )
        matmul_scalar_kernel[grid](A, s, C, A.shape[0], A.shape[1], BLOCK_SIZE=128)
        
        return C