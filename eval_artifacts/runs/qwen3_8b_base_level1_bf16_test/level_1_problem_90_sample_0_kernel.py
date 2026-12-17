import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for cumulative product along a specified dimension
# Supports BF16 input, uses FP32 accumulators, and casts back to input dtype
@triton.jit
def cumprod_kernel(
    x_ptr,  # pointer to input tensor
    out_ptr,  # pointer to output tensor
    dim,  # dimension to compute cumulative product along
    N,  # total number of elements
    BLOCK_SIZE: tl.constexpr,
):
    # Compute the index in the output
    pid = tl.program_id(0)
    # Compute the offset in the output
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # Load input values
    x = tl.load(x_ptr + offset, mask=offset < N, other=0.0)
    # Compute cumulative product
    out = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for i in range(BLOCK_SIZE):
        if i == 0:
            out[i] = x[i]
        else:
            out[i] = out[i - 1] * x[i]
    # Cast back to input dtype
    out = tl.where(tl.is_bfloat16(x.dtype), out.to(tl.bfloat16), out.to(tl.float32))
    # Store output
    tl.store(out_ptr + offset, out, mask=offset < N)

# Custom model using Triton kernel
class ModelNew(nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        # Ensure input is BF16
        x = x.to(torch.bfloat16)
        # Get shape and size
        shape = x.shape
        N = x.numel()
        # Launch Triton kernel
        grid = (triton.cdiv(N, 128),)
        cumprod_kernel[grid](x, x, self.dim, N, 128)
        return x