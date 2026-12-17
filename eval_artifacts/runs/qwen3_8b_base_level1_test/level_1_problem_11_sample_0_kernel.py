import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 4D tensor-matrix multiplication
@triton.jit
def kernel_4d_matmul(A, B, C, b, i, j, k, l, stride_A_b, stride_A_i, stride_A_j, stride_A_l, stride_B_l, stride_B_k, stride_C_b, stride_C_i, stride_C_j, stride_C_k, BLOCK_SIZE: tl.constexpr):
    # Compute the 4D indices
    pid = tl.program_id(0)
    b_idx = pid // (i * j * k)
    pid_in_block = pid % (i * j * k)
    i_idx = pid_in_block // (j * k)
    pid_in_block = pid_in_block % (j * k)
    j_idx = pid_in_block // k
    k_idx = pid_in_block % k

    # Compute the offset in C
    C_offset = b_idx * stride_C_b + i_idx * stride_C_i + j_idx * stride_C_j + k_idx * stride_C_k

    # Compute the offset in A and B
    A_offset = b_idx * stride_A_b + i_idx * stride_A_i + j_idx * stride_A_j
    A_offset += tl.arange(0, BLOCK_SIZE) * stride_A_l
    A_offset += tl.arange(0, k) * stride_A_l
    A_offset = A_offset + tl.arange(0, k) * stride_A_l

    B_offset = tl.arange(0, k) * stride_B_k + tl.arange(0, BLOCK_SIZE)

    # Load A and B
    A_vals = tl.load(A + A_offset, mask=tl.arange(0, BLOCK_SIZE) < l, other=0.0)
    B_vals = tl.load(B + B_offset, mask=tl.arange(0, k) < k, other=0.0)

    # Compute the product
    C_val = tl.dot(A_vals, B_vals)

    # Store the result
    tl.store(C + C_offset, C_val)

# Triton kernel launcher
def launch_4d_matmul(A, B, C, b, i, j, k, l):
    # Compute the grid size
    grid = (i * j * k,)
    kernel_4d_matmul[grid](A, B, C, b, i, j, k, l, A.stride(0), A.stride(1), A.stride(2), A.stride(3), B.stride(0), B.stride(1), C.stride(0), C.stride(1), C.stride(2), C.stride(3), BLOCK_SIZE=1024)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, A, B):
        # Ensure A and B are on the same device
        device = A.device
        b, i, j, l = A.shape
        k = B.shape[1]
        
        # Allocate output tensor
        C = torch.empty((b, i, j, k), dtype=A.dtype, device=device)
        
        # Launch the Triton kernel
        launch_4d_matmul(A, B, C, b, i, j, k, l)
        
        return C