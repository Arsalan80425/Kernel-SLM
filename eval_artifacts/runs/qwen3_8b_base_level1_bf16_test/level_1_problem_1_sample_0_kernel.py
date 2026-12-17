import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for matrix multiplication
@triton.jit
def matmul_kernel(A, B, C, N, stride_A, stride_B, stride_C, BLOCK_SIZE):
    # Each thread computes a single element of the output matrix
    pid = tl.program_id(0)
    row = pid // BLOCK_SIZE
    col = pid % BLOCK_SIZE

    # Initialize accumulator
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    # Compute the block of the output matrix
    for i in range(BLOCK_SIZE):
        # Load A[row, i]
        a = tl.load(A + row * stride_A + i * stride_A, mask=i < N, other=0.0)
        # Load B[i, col]
        b = tl.load(B + i * stride_B + col * stride_B, mask=i < N, other=0.0)
        # Multiply and accumulate
        acc += a * b

    # Store the block to the output matrix
    tl.store(C + row * stride_C + col * stride_C, acc)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        # Ensure inputs are on the correct device and dtype
        A = A.to(torch.bfloat16)
        B = B.to(torch.bfloat16)
        
        # Get dimensions
        N = A.shape[0]
        stride_A = A.stride(0)
        stride_B = B.stride(0)
        stride_C = N * N
        
        # Allocate output
        C = torch.empty((N, N), dtype=torch.bfloat16, device=A.device)
        
        # Launch Triton kernel
        num_warps = 4
        num_stages = 3
        grid = (N + BLOCK_SIZE - 1) // BLOCK_SIZE
        matmul_kernel[grid, num_warps](A, B, C, N, stride_A, stride_B, stride_C, BLOCK_SIZE)
        
        return C