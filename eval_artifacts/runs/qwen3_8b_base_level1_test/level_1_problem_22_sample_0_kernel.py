import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for Tanh activation
@triton.jit
def tanh_kernel(x, out, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    mask = tl.arange(0, BLOCK_SIZE) < n_elements

    # Load data
    x_block = tl.load(x + block_start + mask, mask=mask)
    # Compute Tanh
    out_block = tl.tanh(x_block)
    # Store result
    tl.store(out + block_start + mask, out_block, mask=mask)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure input is contiguous and on the correct device
        x = x.contiguous()
        out = torch.empty_like(x)
        
        # Launch Triton kernel
        n_elements = x.numel()
        grid = (triton.cdiv(n_elements, 128),)
        tanh_kernel[grid](x, out, n_elements, 128)
        
        return out