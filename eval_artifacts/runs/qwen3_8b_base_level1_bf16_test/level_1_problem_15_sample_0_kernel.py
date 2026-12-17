import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for matrix multiplication of lower triangular matrices
triton_kernel_code = """
import triton
import triton.language as tl

@triton.jit
def matmul_lower_tri_kernel(A, B, C, N, BLOCK_SIZE: tl.constexpr):
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    num_block = tl.num_programs(axis=0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    block_mask = tl.arange(0, BLOCK_SIZE) < N

    # Load A and B
    A_block = tl.load(A + block_start + tl.arange(0, BLOCK_SIZE), mask=block_mask)
    B_block = tl.load(B + tl.arange(0, BLOCK_SIZE) * N + block_start, mask=block_mask)

    # Compute the product
    C_block = tl.dot(A_block, B_block)

    # Store the result
    tl.store(C + block_start + tl.arange(0, BLOCK_SIZE), C_block, mask=block_mask)

@triton.jit
def matmul_lower_tri(A, B, C, N, BLOCK_SIZE: tl.constexpr):
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    num_block = tl.num_programs(axis=0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    block_mask = tl.arange(0, BLOCK_SIZE) < N

    # Load A and B
    A_block = tl.load(A + block_start + tl.arange(0, BLOCK_SIZE), mask=block_mask)
    B_block = tl.load(B + tl.arange(0, BLOCK_SIZE) * N + block_start, mask=block_mask)

    # Compute the product
    C_block = tl.dot(A_block, B_block)

    # Store the result
    tl.store(C + block_start + tl.arange(0, BLOCK_SIZE), C_block, mask=block_mask)

@triton.jit
def tril_kernel(C, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    num_block = tl.num_programs(axis=0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    block_mask = tl.arange(0, BLOCK_SIZE) < N

    # Load C
    C_block = tl.load(C + block_start + tl.arange(0, BLOCK_SIZE), mask=block_mask)

    # Apply tril
    C_block = tl.where(tl.arange(0, BLOCK_SIZE)[:, None] > tl.arange(0, BLOCK_SIZE)[None, :], 0, C_block)

    # Store the result
    tl.store(C + block_start + tl.arange(0, BLOCK_SIZE), C_block, mask=block_mask)

# Triton kernel launcher
def matmul_lower_tri_launcher(A, B, C, N, BLOCK_SIZE):
    grid = (triton.cdiv(N, BLOCK_SIZE),)
    matmul_lower_tri[grid](A, B, C, N, BLOCK_SIZE)

def tril_launcher(C, N, BLOCK_SIZE):
    grid = (triton.cdiv(N, BLOCK_SIZE),)
    tril_kernel[grid](C, N, BLOCK_SIZE)
"""

# Load Triton kernel
triton_kernel = load_inline(
    name="triton_kernel",
    cpp_sources=[],
    cuda_sources=[triton_kernel_code],
    functions=["matmul_lower_tri_launcher", "tril_launcher"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, A, B):
        # Ensure inputs are on the correct device and dtype
        A = A.to(device=A.device, dtype=torch.bfloat16)
        B = B.to(device=B.device, dtype=torch.bfloat16)
        
        N = A.shape[0]
        C = torch.empty_like(A)
        
        # Launch matrix multiplication kernel
        triton_kernel.matmul_lower_tri_launcher(A, B, C, N, BLOCK_SIZE=128)
        
        # Launch tril kernel
        triton_kernel.tril_launcher(C, N, BLOCK_SIZE=128)
        
        return C