import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for matrix multiplication (BF16 input, FP32 accumulation, BF16 output)
@triton.jit
def matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the block index
    pid = tl.program_id(axis=0)
    # Compute the block position in the matrix
    m = pid * BLOCK_SIZE
    n = 0
    # Compute the block size
    block_m = min(BLOCK_SIZE, M - m)
    # Initialize the accumulator
    acc = tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=tl.float32)
    # Iterate over the columns of B
    for k in range(0, K, BLOCK_SIZE):
        # Load the A matrix block
        a = tl.load(a_ptr + m + k * stride_ak, None, (block_m, BLOCK_SIZE))
        # Load the B matrix block
        b = tl.load(b_ptr + k * stride_bk + n * stride_bn, None, (BLOCK_SIZE, BLOCK_SIZE))
        # Compute the dot product
        acc += tl.dot(a, b)
    # Store the result
    tl.store(c_ptr + m + n * stride_cn, acc, None)

# Triton kernel for GELU activation (BF16 input, FP32 computation, BF16 output)
@triton.jit
def gelu_kernel(
    x_ptr, y_ptr,
    N,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the block index
    pid = tl.program_id(axis=0)
    # Compute the block position in the matrix
    n = pid * BLOCK_SIZE
    # Compute the block size
    block_n = min(BLOCK_SIZE, N - n)
    # Initialize the result
    y = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    # Iterate over the elements
    for i in range(block_n):
        x = tl.load(x_ptr + n + i, dtype=tl.bfloat16)
        # Compute GELU using the approximation: 0.5 * x * (1 + erf(x / sqrt(2)))
        x_float = tl.to_float(x)
        erf_val = tl.erf(x_float / tl.sqrt(tl.float32(2)))
        y[i] = 0.5 * x_float * (1 + erf_val)
    # Store the result
    tl.store(y_ptr + n, y, None)

# Triton kernel for softmax (BF16 input, FP32 computation, BF16 output)
@triton.jit
def softmax_kernel(
    x_ptr, y_ptr,
    N,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the block index
    pid = tl.program_id(axis=0)
    # Compute the block position in the matrix
    n = pid * BLOCK_SIZE
    # Compute the block size
    block_n = min(BLOCK_SIZE, N - n)
    # Initialize the result
    y = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    # Compute the max value
    max_val = tl.max(x_ptr + n, axis=0)
    # Compute the sum of exponentials
    sum_exp = tl.sum(tl.exp(x_ptr + n - max_val), axis=0)
    # Compute the softmax
    y = tl.exp(x_ptr + n - max_val) / sum_exp
    # Store the result
    tl.store(y_ptr + n, y, None)

# Custom model using Triton kernels
class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        # Matrix multiplication
        M, K = x.shape[0], x.shape[1]
        N = self.out_features
        # Allocate output
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        # Launch matrix multiplication kernel
        grid = (M + 128 - 1) // 128
        matmul_kernel[grid, 1, triton.next_power_of_two(128)](
            x, self.weight, out,
            M, N, K,
            x.stride(0), x.stride(1),
            self.weight.stride(0), self.weight.stride(1),
            out.stride(0), out.stride(1),
            128
        )
        # Add bias
        out += self.bias
        # GELU activation
        out = out.to(torch.float32)
        out = out.contiguous()
        out = torch.empty_like(out, dtype=torch.float32)
        grid = (out.shape[0] + 128 - 1) // 128
        gelu_kernel[grid, 1, triton.next_power_of_two(128)](
            out, out,
            out.shape[0],
            128
        )
        # Softmax
        out = out.to(torch.float32)
        out = out.contiguous()
        out = torch.empty_like(out, dtype=torch.float32)
        grid = (out.shape[0] + 128 - 1) // 128
        softmax_kernel[grid, 1, triton.next_power_of_two(128)](
            out, out,
            out.shape[0],
            128
        )
        # Cast back to original dtype
        out = out.to(x.dtype)
        return out

# Register the model with weights and bias
def get_model():
    model = ModelNew(8192, 8192)
    model.weight = nn.Parameter(torch.randn(8192, 8192, dtype=torch.bfloat16))
    model.bias = nn.Parameter(torch.randn(8192, dtype=torch.bfloat16))
    return model