import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for matrix-vector multiplication (C = A * B)
# Supports BF16 inputs, FP32 accumulators, and output cast to BF16
@triton.jit
def matmul_kernel(A, B, C, M, K, N, stride_am, stride_bm, stride_cm, BLOCK_SIZE):
    # Each thread computes one element of C
    pid = tl.program_id(0)
    # Compute the block's starting row and column
    block_m = pid // (K // BLOCK_SIZE)
    block_k = pid % (K // BLOCK_SIZE)
    # Compute the block's starting row and column in A and B
    start_m = block_m * BLOCK_SIZE
    start_k = block_k * BLOCK_SIZE
    # Initialize accumulator
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    # Iterate over the blocks
    for k in range(start_k, start_k + BLOCK_SIZE, BLOCK_SIZE):
        # Load A and B
        a = tl.load(A + start_m + k, mask=(start_m + k < M) & (k < K), other=0.0)
        b = tl.load(B + k, mask=(k < K), other=0.0)
        # Compute the dot product
        acc += tl.dot(a, b)
    # Store the result
    tl.store(C + start_m, acc, mask=(start_m < M), other=0.0)

# Custom model using Triton kernel
class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        # Ensure inputs are on the correct device and dtype
        A = A.to(torch.bfloat16)
        B = B.to(torch.bfloat16)
        # Ensure A is (M, K), B is (K, 1)
        M, K = A.shape
        K2, N = B.shape
        assert K == K2, "Matrix dimensions do not match"
        # Allocate output
        C = torch.empty((M, N), dtype=torch.bfloat16, device=A.device)
        # Launch Triton kernel
        grid = (M + (K // 128) - 1) // (K // 128)
        matmul_kernel[grid, 1, 128](A, B, C, M, K, N, A.stride(0), B.stride(0), C.stride(0), 128)
        return C