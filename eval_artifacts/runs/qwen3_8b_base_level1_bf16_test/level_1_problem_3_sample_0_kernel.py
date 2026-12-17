import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for batched matrix multiplication
@triton.jit
def batched_mm_kernel(A, B, C, batch_idx, m, n, k, stride_Am, stride_Ak, stride_Bk, stride_Bn, stride_Cm, stride_Cn, BLOCK_SIZE: tl.constexpr):
    # Compute the 2D block index
    pid = tl.program_id(axis=0)
    # Compute the batch index
    batch = pid
    # Compute the offset in A and B
    offs_Am = tl.arange(0, BLOCK_SIZE)
    offs_Ak = tl.arange(0, BLOCK_SIZE)
    offs_Bk = tl.arange(0, BLOCK_SIZE)
    offs_Bn = tl.arange(0, BLOCK_SIZE)
    # Load A and B
    A_block = tl.load(A + batch * stride_Am + offs_Am[:, None] * stride_Ak + offs_Ak[None, :], (BLOCK_SIZE, BLOCK_SIZE), boundary_check=(0, 1))
    B_block = tl.load(B + batch * stride_Bk + offs_Bk[:, None] * stride_Bn + offs_Bn[None, :], (BLOCK_SIZE, BLOCK_SIZE), boundary_check=(0, 1))
    # Compute C
    C_block = tl.dot(A_block, B_block)
    # Store C
    tl.store(C + batch * stride_Cm + offs_Am[:, None] * stride_Cn + offs_Bn[None, :], C_block)

def batched_mm(A, B):
    batch_size, m, k = A.shape
    _, k2, n = B.shape
    assert k == k2
    C = torch.empty((batch_size, m, n), dtype=A.dtype, device=A.device)
    # Launch the kernel
    grid = (batch_size,)
    batched_mm_kernel[grid, (BLOCK_SIZE, BLOCK_SIZE)](A, B, C, torch.arange(batch_size, device=A.device), m, n, k, A.stride(1), A.stride(2), B.stride(1), B.stride(2), C.stride(1), C.stride(2), BLOCK_SIZE)
    return C

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        # Ensure inputs are on the correct device and dtype
        A = A.to(device=torch.device("cuda"), dtype=torch.bfloat16)
        B = B.to(device=torch.device("cuda"), dtype=torch.bfloat16)
        # Perform batched matrix multiplication using Triton kernel
        return batched_mm(A, B)