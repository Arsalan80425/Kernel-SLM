import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for GELU approximation
@triton.jit
def gelu_kernel(x, out, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    mask = block_start < n_elements
    block_x = tl.load(x + block_start, mask=mask)
    block_out = 0.5 * block_x * (1.0 + tl.tanh(tl.sqrt(2.0 / tl.pi) * (block_x + 0.044715 * tl.pow(block_x, 3.0))))
    tl.store(out + block_start, block_out, mask=mask)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x):
        # Ensure input is on the correct device and dtype
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        # Launch Triton kernel
        grid = (triton.cdiv(n_elements, 128),)
        gelu_kernel[grid](x, out, n_elements, 128)
        return out