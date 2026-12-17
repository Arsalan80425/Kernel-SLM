import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for HardTanh activation
@triton.jit
def hardtanh_kernel(x, out, stride_x, stride_out, num_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    mask = tl.arange(0, BLOCK_SIZE) < num_elements
    x_block = tl.load(x + block_start + tl.arange(0, BLOCK_SIZE), mask=mask)
    out_block = tl.where(x_block < -1.0, -1.0, x_block)
    out_block = tl.where(x_block > 1.0, 1.0, out_block)
    tl.store(out + block_start + tl.arange(0, BLOCK_SIZE), out_block, mask=mask)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure output tensor has the same dtype as input
        out = torch.empty_like(x)
        num_elements = x.numel()
        # Launch Triton kernel
        grid = (triton.cdiv(num_elements, 128),)
        hardtanh_kernel[grid](x, out, x.stride(0), out.stride(0), num_elements, 128)
        return out