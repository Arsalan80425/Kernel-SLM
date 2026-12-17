import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for GELU approximation
@triton.jit
def gelu_kernel(x, y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    mask = block_start < n_elements

    # Load data
    x_block = tl.load(x + block_start, mask=mask)
    # Compute GELU approximation: 0.5 * x * (1 + erf(x / sqrt(2)))
    # Using Taylor approximation: 0.5 * x * (1 + 0.047683718 * x * (1 - 0.2843155 * x * (0.2316419 * x)))
    x_abs = tl.abs(x_block)
    x_abs_sq = x_abs * x_abs
    x_abs_cu = x_abs * x_abs_sq
    x_abs_cu = x_abs_cu * 0.2316419
    x_abs_cu = x_abs_cu * -0.2843155
    x_abs_cu = x_abs_cu + 1.0
    x_abs_cu = x_abs_cu * x_abs
    x_abs_cu = x_abs_cu * 0.047683718
    x_abs_cu = x_abs_cu + 1.0
    x_abs_cu = x_abs_cu * x_block
    x_abs_cu = x_abs_cu * 0.5
    # Apply sign
    sign = tl.where(x_block < 0, -1.0, 1.0)
    x_abs_cu = x_abs_cu * sign
    # Store result
    tl.store(y + block_start, x_abs_cu, mask=mask)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure output has same dtype as input
        output_dtype = x.dtype
        # Allocate output tensor
        y = torch.empty_like(x)
        # Launch Triton kernel
        n_elements = x.numel()
        grid = (triton.cdiv(n_elements, 128),)
        gelu_kernel[grid](x, y, n_elements, 128)
        return y