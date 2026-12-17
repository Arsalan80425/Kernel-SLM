import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl

# Triton kernel for matrix multiplication (BF16 inputs, FP32 accumulators, BF16 output)
@triton.jit
def matmul_kernel(A, B, C, M, N, K, stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn, BLOCK_SIZE: tl.constexpr):
    # Each thread computes a single element of the output
    pid = tl.program_id(axis=0)
    num_block_m = tl.num_programs(axis=0)
    num_block_n = tl.num_programs(axis=1)
    num_block_k = tl.num_programs(axis=2)
    
    # Compute the block indices
    block_m = pid // (num_block_n * num_block_k)
    block_n = (pid // num_block_k) % num_block_n
    block_k = pid % num_block_k
    
    # Compute the block offsets
    offs_m = block_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = block_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_k = block_k * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    
    # Load A and B
    a = tl.load(A + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak, mask=offs_k[None, :] < K)
    b = tl.load(B + offs_k[None, :] * stride_bk + offs_n[:, None] * stride_bn, mask=offs_n[:, None] < N)
    
    # Compute the dot product
    c = tl.dot(a, b)
    
    # Store the result
    tl.store(C + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn, c, mask=offs_m[:, None] < M)

# Custom Triton-based model
class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        M, K = A.shape
        K, N = B.shape
        C = torch.empty((M, N), dtype=A.dtype, device=A.device)
        
        # Determine the number of blocks needed
        num_block_m = (M + BLOCK_SIZE - 1) // BLOCK_SIZE
        num_block_n = (N + BLOCK_SIZE - 1) // BLOCK_SIZE
        num_block_k = (K + BLOCK_SIZE - 1) // BLOCK_SIZE
        
        # Launch the kernel
        grid = (num_block_m, num_block_n, num_block_k)
        matmul_kernel[grid](A, B, C, M, N, K, A.stride(0), A.stride(1), B.stride(0), B.stride(1), C.stride(0), C.stride(1), BLOCK_SIZE)
        
        return C