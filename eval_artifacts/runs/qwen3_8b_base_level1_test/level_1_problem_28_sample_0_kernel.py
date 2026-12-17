import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for HardSigmoid activation
@triton.jit
def hardsigmoid_kernel(x, y, stride_x, stride_y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_range = tl.arange(0, BLOCK_SIZE)
    mask = block_range < n_elements - block_start

    # Load data
    x_block = tl.load(x + block_start + block_range, mask=mask, dtype=tl.float32)
    # Apply HardSigmoid: max(0, min(1, x * 0.2 + 0.5))
    y_block = tl.where(x_block < -2.5, 0.0, x_block)
    y_block = tl.where(y_block > 2.5, 1.0, y_block)
    y_block = 0.2 * y_block + 0.5
    # Store result
    tl.store(y + block_start + block_range, y_block, mask=mask)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure input is on the correct device and dtype
        x = x.contiguous()
        output = torch.empty_like(x)
        n_elements = x.numel()
        # Launch Triton kernel
        grid = (triton.cdiv(n_elements, 128),)
        hardsigmoid_kernel[grid](x, output, x.stride(0), output.stride(0), n_elements, 128)
        return output