import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 4D tensor-matrix multiplication
@triton.jit
def tensor_matrix_mult_kernel(
    A, B, C,
    b, i, j, l, k,
    BLOCK_SIZE: tl.constexpr,
    num_warps: tl.constexpr,
    num_stages: tl.constexpr
):
    # Compute the 4D index
    pid = tl.program_id(0)
    b_idx = pid // (i * j * k)
    pid = pid % (i * j * k)
    i_idx = pid // (j * k)
    pid = pid % (j * k)
    j_idx = pid // k
    k_idx = pid % k

    # Compute the offset for A and B
    a_offsets = tl.arange(0, BLOCK_SIZE)
    b_offsets = tl.arange(0, BLOCK_SIZE)

    # Load A and B
    a = tl.load(A + b_idx * i * j * l + i_idx * j * l + j_idx * l + a_offsets, mask=a_offsets < l, other=0.0)
    b = tl.load(B + b_offsets, mask=b_offsets < k, other=0.0)

    # Compute the product
    c = tl.dot(a, b)

    # Store the result
    tl.store(C + b_idx * i * j * k + i_idx * j * k + j_idx * k + k_idx, c)

# Triton kernel launcher
def tensor_matrix_mult(A, B, dtype):
    b, i, j, l = A.shape
    _, k = B.shape
    C = torch.empty((b, i, j, k), dtype=dtype, device=A.device)

    # Determine the block size
    BLOCK_SIZE = 128
    num_warps = 4
    num_stages = 2

    # Launch the kernel
    grid = (b * i * j * k,)
    tensor_matrix_mult_kernel[grid, (BLOCK_SIZE, ), (num_stages, )](
        A, B, C,
        b, i, j, l, k,
        BLOCK_SIZE,
        num_warps,
        num_stages
    )

    return C

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, A, B):
        # Ensure inputs are on the same device and dtype
        dtype = A.dtype
        A = A.to(torch.bfloat16)
        B = B.to(torch.bfloat16)
        C = tensor_matrix_mult(A, B, dtype)
        return C