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
    # Iterate over the columns of A and rows of B
    for k in range(0, K, BLOCK_SIZE):
        a = tl.load(A + block_start_m + k * stride_am, (BLOCK_SIZE, BLOCK_SIZE), boundary_check=(0, 1))
        b = tl.load(B + k * stride_ab + block_start_n, (BLOCK_SIZE, BLOCK_SIZE), boundary_check=(0, 1))
        acc += tl.dot(a, b)
    # Write the result to the output matrix
    tl.store(C + block_start_m * stride_cm + block_start_n, acc, boundary_check=(0, 1))

# Triton kernel for min operation
@triton.jit
def min_kernel(A, B, C, M, N, stride_am, stride_ab, stride_cm, stride_cn, BLOCK_SIZE):
    # Each thread computes a single element of the output
    pid = tl.program_id(0)
    # Compute the block position in the output matrix
    block_m = pid // (tl.num_programs(0) // tl.num_programs(1))
    block_n = pid % (tl.num_programs(0) // tl.num_programs(1))
    # Compute the block start indices
    block_start_m = block_m * BLOCK_SIZE
    block_start_n = block_n * BLOCK_SIZE
    # Initialize the result
    result = tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=tl.float32)
    # Iterate over the block
    for m in range(BLOCK_SIZE):
        for n in range(BLOCK_SIZE):
            a = tl.load(A + block_start_m + m * stride_am + n)
            b = tl.load(B + block_start_n + m * stride_ab + n)
            result[m, n] = tl.min(a, b)
    # Write the result to the output matrix
    tl.store(C + block_start_m * stride_cm + block_start_n, result, boundary_check=(0, 1))

# Triton kernel for subtraction
@triton.jit
def sub_kernel(A, B, C, M, N, stride_am, stride_ab, stride_cm, stride_cn, BLOCK_SIZE):
    # Each thread computes a single element of the output
    pid = tl.program_id(0)
    # Compute the block position in the output matrix
    block_m = pid // (tl.num_programs(0) // tl.num_programs(1))
    block_n = pid % (tl.num_programs(0) // tl.num_programs(1))
    # Compute the block start indices
    block_start_m = block_m * BLOCK_SIZE
    block_start_n = block_n * BLOCK_SIZE
    # Iterate over the block
    for m in range(BLOCK_SIZE):
        for n in range(BLOCK_SIZE):
            a = tl.load(A + block_start_m + m * stride_am + n)
            b = tl.load(B + block_start_n + m * stride_ab + n)
            result = a - b
            tl.store(C + block_start_m * stride_cm + block_start_n + m * stride_cn + n, result)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, constant):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.constant = constant

    def forward(self, x):
        # Matrix multiplication
        M = x.shape[0]
        K = self.in_features
        N = self.out_features
        # Allocate output
        output = torch.empty((M, N), dtype=x.dtype, device=x.device)
        # Launch matmul kernel
        grid = (triton.cdiv(N, 128), triton.cdiv(M, 128))
        matmul_kernel[grid](x, torch.tensor(self.constant).view(1, 1), output, M, N, K, x.stride(0), x.stride(1), output.stride(0), output.stride(1), 128)
        # Min operation
        # Allocate output
        output_min = torch.empty((M, N), dtype=x.dtype, device=x.device)
        # Launch min kernel
        grid = (triton.cdiv(N, 128), triton.cdiv(M, 128))
        min_kernel[grid](output, torch.tensor(self.constant).view(1, 1), output_min, M, N, output.stride(0), output.stride(1), output_min.stride(0), output_min.stride(1), 128)
        # Subtraction
        # Allocate output
        output_final = torch.empty((M, N), dtype=x.dtype, device=x.device)
        # Launch sub kernel
        grid = (triton.cdiv(N, 128), triton.cdiv(M, 128))
        sub_kernel[grid](output_min, torch.tensor(self.constant).view(1, 1), output_final, M, N, output_min.stride(0), output_min.stride(1), output_final.stride(0), output_final.stride(1), 128)
        return output_final