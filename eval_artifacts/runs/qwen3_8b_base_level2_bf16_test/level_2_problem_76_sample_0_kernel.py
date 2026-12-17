import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl

# Triton kernel for matrix multiplication with bias and ReLU
@triton.jit
def matmul_add_relu_kernel(
    x_ptr,  # pointer to input tensor (batch_size, in_features)
    weight_ptr,  # pointer to weight tensor (out_features, in_features)
    bias_ptr,  # pointer to bias tensor (out_features)
    out_ptr,  # pointer to output tensor (batch_size, out_features)
    batch_size, in_features, out_features,
    BLOCK_SIZE: tl.constexpr,
    num_warps: tl.constexpr,
    num_stages: tl.constexpr
):
    # Compute the position within the matrix
    pid = tl.program_id(axis=0)
    num_block = tl.num_programs(axis=0)
    block_size = tl.num_programs(axis=0) * BLOCK_SIZE
    block_idx = pid // num_block
    block_idx = block_idx * block_size
    block_idx = block_idx + pid % num_block

    # Compute the row and column indices
    row = block_idx // in_features
    col = block_idx % in_features

    # Load the input row
    x = tl.load(x_ptr + row * in_features + col, mask=col < in_features, other=0.0)

    # Compute the matrix multiplication
    acc = tl.zeros((out_features,), dtype=tl.float32)
    for i in range(in_features):
        weight = tl.load(weight_ptr + i * out_features + row, mask=i < in_features, other=0.0)
        acc += x[i] * weight

    # Add bias
    bias = tl.load(bias_ptr + row, mask=row < out_features, other=0.0)
    acc += bias

    # Apply ReLU
    acc = tl.maximum(acc, 0.0)

    # Store the result
    tl.store(out_ptr + row * out_features + col, acc)

# Custom model using Triton kernel
class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias_shape = bias_shape
        self.weight = torch.randn(out_features, in_features, dtype=torch.bfloat16)
        self.bias = torch.randn(out_features, dtype=torch.bfloat16)

    def forward(self, x):
        # Ensure input is in bfloat16
        x = x.to(torch.bfloat16)
        # Allocate output
        out = torch.empty_like(x)
        # Launch Triton kernel
        grid = (x.size(0),)
        matmul_add_relu_kernel[grid](
            x, self.weight, self.bias, out,
            x.size(0), self.in_features, self.out_features,
            BLOCK_SIZE=128,
            num_warps=4,
            num_stages=2
        )
        return out