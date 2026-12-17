import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for matrix multiplication
@triton.jit
def matmul_kernel(A, B, C, M, N, K, stride_am, stride_ab, stride_cm, stride_cn, BLOCK_SIZE):
    # Each thread computes a single element of the output
    pid = tl.program_id(0)
    # Compute the block position in the output matrix
    block_m = pid // (tl.num_programs(0) // tl.num_programs(1))
    block_n = pid % (tl.num_programs(0) // tl.num_programs(1))
    # Compute the block start indices
    block_start_m = block_m * BLOCK_SIZE
    block_start_n = block_n * BLOCK_SIZE
    # Initialize the accumulator
    acc = tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=tl.float32)
    # Iterate over the k dimension
    for k in range(0, K, BLOCK_SIZE):
        a = tl.load(A + block_start_m + k * stride_am, (BLOCK_SIZE, BLOCK_SIZE), boundary_check=(0, 1))
        b = tl.load(B + k * stride_ab + block_start_n, (BLOCK_SIZE, BLOCK_SIZE), boundary_check=(0, 1))
        acc += tl.dot(a, b)
    # Write the result to the output matrix
    tl.store(C + block_start_m * stride_cm + block_start_n, acc)

# Triton kernel for GELU activation
@triton.jit
def gelu_kernel(x, y, N, BLOCK_SIZE):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    # Load the block of data
    x_block = tl.load(x + block_start, (BLOCK_SIZE,), boundary_check=(0,))
    # Compute GELU
    y_block = 0.5 * x_block * (1.0 + tl.erf(x_block / tl.sqrt(2.0)))
    # Write the result
    tl.store(y + block_start, y_block)

# Triton kernel for softmax
@triton.jit
def softmax_kernel(x, y, N, BLOCK_SIZE):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    # Load the block of data
    x_block = tl.load(x + block_start, (BLOCK_SIZE,), boundary_check=(0,))
    # Compute max and exp
    max_val = tl.max(x_block)
    exp_vals = tl.exp(x_block - max_val)
    # Compute sum
    sum_vals = tl.sum(exp_vals)
    # Normalize
    y_block = exp_vals / sum_vals
    # Write the result
    tl.store(y + block_start, y_block)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        # Matrix multiplication
        M, K = x.shape
        N = self.out_features
        # Allocate output
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        # Launch matmul kernel
        grid = (triton.cdiv(N, 128),)
        matmul_kernel[grid](x, torch.randn((self.out_features, self.in_features), dtype=x.dtype, device=x.device), out, M, N, K, x.stride(0), x.stride(1), out.stride(0), out.stride(1), 128)
        # GELU activation
        gelu_out = torch.empty_like(out)
        grid = (triton.cdiv(N, 128),)
        gelu_kernel[grid](out, gelu_out, N, 128)
        # Softmax
        softmax_out = torch.empty_like(gelu_out)
        grid = (triton.cdiv(N, 128),)
        softmax_kernel[grid](gelu_out, softmax_out, N, 128)
        return softmax_out