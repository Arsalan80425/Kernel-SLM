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
    num_block_m = tl.num_programs(axis=0)
    num_block_n = tl.num_programs(axis=1)
    block_m = pid // num_block_n
    block_n = pid % num_block_n

    # Compute the block offset
    offs_m = block_m * BLOCK_SIZE
    offs_n = block_n * BLOCK_SIZE
    offs_k = tl.arange(0, BLOCK_SIZE)

    # Load A and B
    a = tl.load(A + offs_m + offs_k * stride_am, mask=offs_k < K, other=0.0)
    b = tl.load(B + offs_k + offs_n * stride_bk, mask=offs_k < K, other=0.0)

    # Compute the dot product
    c = tl.dot(a, b)

    # Store the result
    tl.store(C + offs_m + offs_n * stride_cm, c, mask=offs_m < M and offs_n < N)

def matmul(A, B):
    M, K = A.shape
    K, N = B.shape
    C = torch.empty((M, N), dtype=A.dtype, device=A.device)
    grid = (triton.cdiv(M, 128), triton.cdiv(N, 128), 1)
    matmul_kernel[grid](A, B, C, M, N, K, A.stride(0), A.stride(1), B.stride(0), B.stride(1), C.stride(0), C.stride(1), 128)
    return C

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        # Ensure inputs are on the same device and dtype
        A = A.to(device=A.device, dtype=torch.bfloat16)
        B = B.to(device=A.device, dtype=torch.bfloat16)
        # Perform matrix multiplication using Triton kernel
        return matmul(A, B)