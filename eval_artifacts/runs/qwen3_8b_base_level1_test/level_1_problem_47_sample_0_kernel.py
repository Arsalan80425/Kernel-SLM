import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl

# Triton kernel for sum reduction
@triton.jit
def sum_reduction_kernel(x, out, dim, stride_x, stride_out, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    mask = tl.where(block_end > n_elements, n_elements - block_start, BLOCK_SIZE)

    # Load data
    x_block = tl.load(x + block_start, mask=mask, other=0.0)
    # Sum
    sum_val = tl.sum(x_block, axis=0)
    # Store result
    tl.store(out + pid, sum_val)

def sum_reduction_launcher(x, dim, out_shape):
    n_elements = x.shape[dim]
    num_blocks = (n_elements + triton.cdiv(1, 16) - 1) // 16
    grid = (num_blocks,)
    sum_reduction_kernel[grid](x, out, dim, x.stride(dim), out.stride(0), n_elements, 16)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure input is contiguous
        x = x.contiguous()
        # Compute output shape
        out_shape = list(x.shape)
        out_shape[self.dim] = 1
        out_shape = tuple(out_shape)
        # Initialize output tensor
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        # Launch kernel
        sum_reduction_launcher(x, self.dim, out)
        return out