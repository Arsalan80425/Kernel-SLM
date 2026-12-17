import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for HardTanh activation
@triton.jit
def hardtanh_kernel(x, out, stride_x, stride_out, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_range = tl.arange(0, BLOCK_SIZE)
    mask = block_range < n_elements - block_start

    # Load data
    x_block = tl.load(x + block_start + block_range, mask=mask, dtype=tl.bfloat16)
    # Apply HardTanh
    out_block = tl.where(x_block < -1.0, -1.0, x_block)
    out_block = tl.where(x_block > 1.0, 1.0, out_block)
    # Store result
    tl.store(out + block_start + block_range, out_block, mask=mask)

def get_grid(n_elements):
    return (n_elements + 1023) // 1024,  # BLOCK_SIZE = 1024

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure input is in BF16
        x = x.to(torch.bfloat16)
        # Allocate output
        out = torch.empty_like(x)
        # Launch Triton kernel
        grid = get_grid(x.numel())
        hardtanh_kernel[grid](x, out, x.stride(0), out.stride(0), x.numel(), 1024)
        return out.to(x.dtype)