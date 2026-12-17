import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for ReLU
@triton.jit
def relu_kernel(x, out, stride_x, stride_out, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    mask = block_start + tl.arange(0, BLOCK_SIZE) < n_elements

    # Load data
    x_block = tl.load(x + block_start + tl.arange(0, BLOCK_SIZE), mask=mask)
    # Apply ReLU
    out_block = tl.where(x_block >= 0, x_block, tl.zeros_like(x_block))
    # Store result
    tl.store(out + block_start + tl.arange(0, BLOCK_SIZE), out_block, mask=mask)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure input is in BF16
        if x.dtype != torch.bfloat16:
            x = x.to(torch.bfloat16)
        
        # Allocate output
        out = torch.empty_like(x)
        
        # Launch Triton kernel
        n_elements = x.numel()
        grid = (triton.cdiv(n_elements, 128),)
        relu_kernel[grid](x, out, x.stride(0), out.stride(0), n_elements, 128)
        
        return out