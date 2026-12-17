import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for Swish activation
@triton.jit
def swish_kernel(x, out, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    mask = tl.arange(0, BLOCK_SIZE) < n_elements

    # Load x
    x_block = tl.load(x + block_start + mask, mask=mask, dtype=tl.bfloat16)
    # Compute sigmoid(x) using approximation
    x_float = tl.where(x_block < -20, tl.zeros_like(x_block), x_block)
    x_float = tl.where(x_block > 20, tl.full_like(x_block, 1.0), x_float)
    sig = x_float / (1 + tl.exp(-x_float))
    # Compute Swish
    out_block = x_block * sig
    # Store result
    tl.store(out + block_start, out_block, mask=mask)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure input is in BF16
        x = x.to(torch.bfloat16)
        # Allocate output
        out = torch.empty_like(x)
        # Launch Triton kernel
        n_elements = x.numel()
        grid = (triton.cdiv(n_elements, 128),)
        swish_kernel[grid](x, out, n_elements, 128)
        return out.to(x.dtype)