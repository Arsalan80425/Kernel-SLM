import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl

# Triton kernel for masked cumulative sum
@triton.jit
def masked_cumsum_kernel(
    x_ptr, mask_ptr, out_ptr,
    n_elements, dim,
    BLOCK_SIZE: tl.constexpr,
    num_warps: tl.constexpr,
    num_stages: tl.constexpr
):
    # Compute the index in the dimension
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = tl.load(mask_ptr + offset, mask=tl.load(mask_ptr + offset))
    x = tl.load(x_ptr + offset, mask=mask)
    # Compute the cumulative sum
    tl.store(out_ptr + offset, x)
    # Compute the cumulative sum along the dimension
    for i in range(1, n_elements):
        if i % BLOCK_SIZE == 0:
            tl.store(out_ptr + offset, x)
            x = tl.load(x_ptr + offset)
        else:
            x += tl.load(x_ptr + offset)
        tl.store(out_ptr + offset, x)

# Triton kernel launcher
def masked_cumsum(x, mask, dim):
    n_elements = x.numel()
    BLOCK_SIZE = 128
    num_warps = 4
    num_stages = 2
    grid = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
    masked_cumsum_kernel[grid, num_warps, num_stages](
        x, mask, x,
        n_elements, dim,
        BLOCK_SIZE, num_warps, num_stages
    )
    return x

class ModelNew(nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x, mask):
        # Ensure inputs are on the same device and dtype
        x = x.to(device=x.device, dtype=torch.bfloat16)
        mask = mask.to(device=x.device, dtype=torch.bool)
        # Perform masked cumulative sum using Triton kernel
        return masked_cumsum(x, mask, self.dim)