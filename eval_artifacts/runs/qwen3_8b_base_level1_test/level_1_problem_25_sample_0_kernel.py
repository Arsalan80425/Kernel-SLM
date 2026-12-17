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

    # Load data
    x_block = tl.load(x + block_start + mask, mask=mask)
    # Compute sigmoid(x) using approximation
    x_sigmoid = tl.sigmoid(x_block)
    # Compute Swish(x) = x * sigmoid(x)
    out_block = x_block * x_sigmoid
    # Store result
    tl.store(out + block_start, out_block, mask=mask)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure output has the same dtype as input
        out = torch.empty_like(x)
        # Compute number of elements
        n_elements = x.numel()
        # Launch Triton kernel
        grid = (triton.cdiv(n_elements, 128),)
        swish_kernel[grid](x, out, n_elements, 128)
        return out