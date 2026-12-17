import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for max reduction
@triton.jit
def max_reduction_kernel(x, out, dim, stride, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    mask = tl.where(block_end > n_elements, n_elements - block_start, BLOCK_SIZE)

    # Load data
    x_block = tl.load(x + block_start, mask=mask, other=-float('inf'))
    # Compute max
    max_val = tl.max(x_block)
    # Store result
    tl.store(out + pid, max_val)

def max_reduction(x, dim):
    # Get shape
    shape = x.shape
    size = shape[dim]
    # Compute output shape
    out_shape = list(shape)
    out_shape[dim] = 1
    out_shape = tuple(out_shape)
    # Compute output
    out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
    # Launch kernel
    grid = (triton.cdiv(size, 64),)
    max_reduction_kernel[grid](x, out, dim, x.stride(dim), size, 64)
    return out

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return max_reduction(x, self.dim)