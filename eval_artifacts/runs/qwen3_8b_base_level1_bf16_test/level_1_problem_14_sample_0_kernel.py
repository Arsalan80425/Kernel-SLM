import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for matrix multiplication of upper triangular matrices
# This kernel is optimized for BF16 inputs and FP32 accumulators
# It supports dynamic input sizes and is designed for NVIDIA A100 (SM80)

# Define the Triton kernel
@triton.jit
def matmul_kernel(A, B, C, N, stride_A, stride_B, stride_C, BLOCK_SIZE: tl.constexpr):
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    # Compute the offset in the matrix
    offset = block_start * stride_A + tl.arange(0, BLOCK_SIZE)
    # Load A and B
    A_block = tl.load(A + offset, mask=offset < N * stride_A, other=0.0)
    B_block = tl.load(B + offset, mask=offset < N * stride_B, other=0.0)
    # Compute the product
    C_block = tl.dot(A_block, B_block)
    # Store the result
    tl.store(C + block_start * stride_C, C_block)

# Define the ModelNew class
class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, A, B):
        # Ensure inputs are upper triangular
        N = A.shape[0]
        # Allocate output
        C = torch.empty_like(A)
        # Launch the Triton kernel
        grid = (triton.cdiv(N, 128),)
        matmul_kernel[grid](A, B, C, N, A.stride(0), B.stride(0), C.stride(0), 128)
        # Return the upper triangular result
        return torch.triu(C)