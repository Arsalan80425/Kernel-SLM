import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for ELU activation
@triton.jit
def elu_kernel(x, y, alpha, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    mask = tl.arange(0, BLOCK_SIZE) < n_elements
    x_block = tl.load(x + block_start + mask, mask)
    y_block = tl.where(x_block > 0, x_block, alpha * (tl.exp(x_block) - 1))
    tl.store(y + block_start, y_block, mask)

class ModelNew(nn.Module):
    def __init__(self, alpha: float = 1.0):
        super(ModelNew, self).__init__()
        self.alpha = alpha
        self.register_buffer('dummy', torch.tensor(0.0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure output has same dtype as input
        output = torch.empty_like(x)
        # Launch Triton kernel
        n_elements = x.numel()
        grid = (triton.cdiv(n_elements, 128),)
        elu_kernel[grid](x, output, self.alpha, n_elements, 128)
        return output