import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl

# Triton kernel for matrix multiplication with bias and ReLU
@triton.jit
def matmul_add_relu_kernel(
    x_ptr, bias_ptr, out_ptr,
    n_cols, n_rows, n_batches,
    stride_x, stride_bias, stride_out,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output matrix
    pid = tl.program_id(0)
    num_blocks = (n_rows + BLOCK_SIZE - 1) // BLOCK_SIZE
    block_row = pid % num_blocks
    block_col = pid // num_blocks

    # Compute the offset in the output matrix
    row = block_row * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    col = block_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # Load x matrix
    x = tl.load(x_ptr + row[:, None] * stride_x + col[None, :], (BLOCK_SIZE, BLOCK_SIZE), boundary_check=(0, 1))
    # Load bias
    bias = tl.load(bias_ptr + col, (BLOCK_SIZE,), boundary_check=(0,))

    # Compute matrix multiplication
    acc = tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=tl.float32)
    for k in range(0, n_cols, BLOCK_SIZE):
        x_k = tl.load(x_ptr + row[:, None] * stride_x + (k + col)[None, :], (BLOCK_SIZE, BLOCK_SIZE), boundary_check=(0, 1))
        acc += tl.dot(x, x_k.T, acc)
    acc += bias[None, :]

    # Apply ReLU
    acc = tl.maximum(acc, 0.0)

    # Store the result
    tl.store(out_ptr + row[:, None] * stride_out + col[None, :], acc, (BLOCK_SIZE, BLOCK_SIZE))

# Custom model using Triton kernel
class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias_shape = bias_shape
        self.register_buffer('bias', torch.randn(bias_shape))

    def forward(self, x):
        batch_size = x.size(0)
        n_cols = self.in_features
        n_rows = self.out_features
        n_batches = batch_size

        # Ensure x is in FP32
        x = x.to(torch.float32)
        bias = self.bias.to(x.dtype)

        # Allocate output
        out = torch.empty((batch_size, n_rows), device=x.device, dtype=x.dtype)

        # Launch Triton kernel
        grid = (triton.cdiv(n_rows, 128),)
        matmul_add_relu_kernel[grid](
            x, bias, out,
            n_cols, n_rows, n_batches,
            x.stride(1), bias.stride(0), out.stride(1),
            128
        )

        return out