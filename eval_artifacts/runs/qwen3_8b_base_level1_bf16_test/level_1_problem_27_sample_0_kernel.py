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
    block_range = tl.arange(0, BLOCK_SIZE)
    mask = block_range < n_elements - block_start

    # Load data
    x_block = tl.load(x + block_start + block_range, mask=mask, dtype=tl.bfloat16)
    # Compute SELU
    alpha = 1.6732867
    scale = 1.05070098
    x_alpha = alpha * x_block
    x_exp = tl.exp(x_alpha)
    y_block = tl.where(x_block < 0, x_exp - 1, x_block)
    y_block = scale * y_block
    # Store result
    tl.store(y + block_start + block_range, y_block, mask=mask)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        # No parameters needed for SELU

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure input is in BF16
        if x.dtype != torch.bfloat16:
            x = x.to(torch.bfloat16)
        # Allocate output
        y = torch.empty_like(x)
        # Launch Triton kernel
        n_elements = x.numel()
        grid = (triton.cdiv(n_elements, 128),)
        selu_kernel[grid](x, y, x.stride(0), y.stride(0), n_elements, 128)
        return y