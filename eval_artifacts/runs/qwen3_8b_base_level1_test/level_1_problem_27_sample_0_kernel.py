import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for SELU activation
@triton.jit
def selu_kernel(x, y, stride_x, stride_y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    mask = tl.arange(0, BLOCK_SIZE) < n_elements
    x_block = tl.load(x + block_start + tl.arange(0, BLOCK_SIZE), mask=mask)
    alpha = 1.6732867
    scale = 1.05070098
    x_block = tl.where(x_block < 0, x_block * alpha + 1.0, x_block)
    y_block = x_block * scale
    tl.store(y + block_start + tl.arange(0, BLOCK_SIZE), y_block, mask=mask)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure input is contiguous and of appropriate type
        x = x.contiguous()
        output = torch.empty_like(x)
        n_elements = x.numel()
        # Launch Triton kernel
        grid = (triton.cdiv(n_elements, 128),)
        selu_kernel[grid](x, output, x.stride(0), output.stride(0), n_elements, 128)
        return output