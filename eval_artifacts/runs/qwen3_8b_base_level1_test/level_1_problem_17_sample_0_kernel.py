import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for matrix multiplication
@triton.jit
def matmul_kernel(A, B, C, M, N, K, stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn, BLOCK_SIZE: tl.constexpr):
    # Each thread computes a single element of the output
    pid = tl.program_id(axis=0)
    # Compute the block's (m, n) position
    block_m = pid // (triton.cdiv(N, BLOCK_SIZE))
    block_n = pid % (triton.cdiv(N, BLOCK_SIZE))
    # Compute the block's (k) position
    block_k = 0
    # Compute the starting index in A and B
    m = block_m * BLOCK_SIZE
    n = block_n * BLOCK_SIZE
    # Initialize accumulator
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    # Iterate over k
    for k in range(0, K, BLOCK_SIZE):
        a = tl.load(A + m + k * stride_am, None, (BLOCK_SIZE,))
        b = tl.load(B + k + n * stride_bk, None, (BLOCK_SIZE,))
        acc += tl.dot(a, b)
    # Write the result
    tl.store(C + m + n * stride_cn, acc)

def matmul(A, B):
    M, K = A.shape
    K, N = B.shape
    # Allocate output
    C = torch.empty((M, N), dtype=A.dtype, device=A.device)
    # Launch the kernel
    grid = (triton.cdiv(N, 128),)
    matmul_kernel[grid](A, B, C, M, N, K, A.stride(0), A.stride(1), B.stride(0), B.stride(1), C.stride(0), C.stride(1), 128)
    return C

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return matmul(A, B)