import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for Softplus activation
@triton.jit
def softplus_kernel(x, y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    mask = block_start + tl.arange(0, BLOCK_SIZE) < n_elements

    # Load data
    x_block = tl.load(x + block_start, mask=mask, dtype=tl.bfloat16)
    # Compute Softplus: softplus(x) = log(1 + exp(x))
    exp_x = tl.exp(x_block)
    y_block = tl.log(tl.where(exp_x < 1e5, 1 + exp_x, 1e5))
    # Store result
    tl.store(y + block_start, y_block, mask=mask)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure input is in BF16
        x = x.to(torch.bfloat16)
        # Allocate output
        y = torch.empty_like(x)
        # Launch Triton kernel
        n_elements = x.numel()
        grid = (triton.cdiv(n_elements, 128),)
        softplus_kernel[grid](x, y, n_elements, 128)
        return y.to(x.dtype)