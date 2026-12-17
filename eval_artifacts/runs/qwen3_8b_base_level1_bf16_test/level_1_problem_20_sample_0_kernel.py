import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for LeakyReLU
@triton.jit
def leaky_relu_kernel(x, out, negative_slope, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    mask = tl.arange(0, BLOCK_SIZE) < n_elements
    x_block = tl.load(x + block_start + mask, mask=mask)
    out_block = tl.where(x_block >= 0, x_block, x_block * negative_slope)
    tl.store(out + block_start, out_block, mask=mask)

class ModelNew(nn.Module):
    def __init__(self, negative_slope: float = 0.01):
        super(ModelNew, self).__init__()
        self.negative_slope = negative_slope

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure input is in BF16
        if x.dtype != torch.bfloat16:
            x = x.to(torch.bfloat16)
        
        # Allocate output tensor
        out = torch.empty_like(x)
        
        # Launch Triton kernel
        n_elements = x.numel()
        grid = (triton.cdiv(n_elements, 128),)
        leaky_relu_kernel[grid](x, out, self.negative_slope, n_elements, 128)
        
        # Cast back to original dtype if needed
        if x.dtype == torch.bfloat16:
            return out
        else:
            return out.to(x.dtype)