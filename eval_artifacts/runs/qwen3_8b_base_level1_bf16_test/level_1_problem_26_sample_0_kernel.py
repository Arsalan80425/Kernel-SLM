import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for GELU activation (approximation using erf)
@triton.jit
def gelu_kernel(x, y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    mask = tl.arange(0, BLOCK_SIZE) < n_elements

    # Load data
    x_block = tl.load(x + block_start + mask, mask=mask)
    y_block = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    # Compute GELU approximation: 0.5 * x * (1 + erf(x / sqrt(2)))
    x_div_sqrt2 = x_block / tl.sqrt(tl.float32(2))
    erf_x_div_sqrt2 = tl.erf(x_div_sqrt2)
    y_block = 0.5 * x_block * (1.0 + erf_x_div_sqrt2)

    # Store results
    tl.store(y + block_start, y_block, mask=mask)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure input is in BF16
        if x.dtype != torch.bfloat16:
            x = x.to(torch.bfloat16)
        
        # Allocate output tensor
        output = torch.empty_like(x)
        
        # Launch Triton kernel
        n_elements = x.numel()
        grid = (triton.cdiv(n_elements, 128),)
        gelu_kernel[grid](x, output, n_elements, 128)
        
        return output