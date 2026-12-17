import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for Sigmoid activation
@triton.jit
def sigmoid_kernel(x, y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    mask = tl.arange(0, BLOCK_SIZE) < n_elements
    x_block = tl.load(x + block_start + mask, mask)
    y_block = 1.0 / (1.0 + tl.exp(-x_block))
    tl.store(y + block_start + mask, y_block, mask)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure output has the same dtype as input
        output = torch.empty_like(x)
        # Compute number of elements
        n_elements = x.numel()
        # Launch Triton kernel
        grid = (triton.cdiv(n_elements, 128),)
        sigmoid_kernel[grid](x, output, n_elements, 128)
        return output