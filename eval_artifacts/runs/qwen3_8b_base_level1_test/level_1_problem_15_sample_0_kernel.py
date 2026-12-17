import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl

# Triton kernel for matrix multiplication of lower triangular matrices
@triton.jit
def matmul_lower_tri_kernel(A, B, C, N, stride_A, stride_B, stride_C, BLOCK_SIZE):
    # Each thread computes a single element of the output matrix
    pid = tl.program_id(0)
    row = pid
    col = pid

    # Initialize accumulator
    acc = tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=tl.float32)

    # Iterate over blocks
    for i in range(0, N, BLOCK_SIZE):
        # Load A's block
        a_ptr = A + i * stride_A + row * stride_A
        a_block = tl.load(a_ptr, mask=tl.arange(0, BLOCK_SIZE) < (N - i), other=0.0)
        a_block = tl.tril(a_block)

        # Load B's block
        b_ptr = B + i * stride_B + col * stride_B
        b_block = tl.load(b_ptr, mask=tl.arange(0, BLOCK_SIZE) < (N - i), other=0.0)
        b_block = tl.tril(b_block)

        # Compute the dot product
        acc += tl.dot(a_block, b_block)

    # Write the result
    C += row * stride_C + col * stride_C
    tl.store(C, acc)

# Triton kernel launcher
def matmul_lower_tri(A, B, C, N, dtype):
    # Ensure the output matrix is initialized
    C = C.clone(memory_format=torch.contiguous_format)
    grid = (triton.cdiv(N, 128),)
    matmul_lower_tri_kernel[grid](A, B, C, N, A.stride(0), B.stride(0), C.stride(0), 128)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, A, B):
        """
        Performs matrix multiplication of lower triangular matrices A and B.

        Args:
            A (torch.Tensor): Lower triangular matrix of shape (N, N).
            B (torch.Tensor): Lower triangular matrix of shape (N, N).

        Returns:
            torch.Tensor: The result of matrix multiplication C of shape (N, N).
        """
        N = A.size(0)
        C = torch.empty_like(A)
        matmul_lower_tri(A, B, C, N, A.dtype)
        return C