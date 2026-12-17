import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for reverse cumulative sum
@triton.jit
def reverse_cumsum_kernel(
    x_ptr,  # Pointer to input tensor
    out_ptr,  # Pointer to output tensor
    n_elements,  # Total number of elements
    dim,  # Dimension along which to perform the operation
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    mask = block_start < n_elements

    # Compute the offset in the dimension
    offset = tl.arange(0, BLOCK_SIZE)
    offset = offset + tl.arange(0, 1) * n_elements

    # Load values
    x = tl.load(x_ptr + offset, mask=mask)
    # Compute reverse cumulative sum
    cum_sum = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for i in range(BLOCK_SIZE):
        cum_sum[i] = x[i] + (cum_sum[i - 1] if i > 0 else 0)
    # Store results
    tl.store(out_ptr + offset, cum_sum, mask=mask)

def reverse_cumsum(x, dim):
    # Ensure x is contiguous
    x = x.contiguous()
    # Get shape
    shape = x.shape
    # Compute total number of elements
    n_elements = x.numel()
    # Compute grid size
    grid = (triton.cdiv(n_elements, 1024),)
    # Allocate output
    out = torch.empty_like(x)
    # Launch kernel
    reverse_cumsum_kernel[grid](x, out, n_elements, dim, 1024)
    return out

class ModelNew(nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        return reverse_cumsum(x, self.dim)