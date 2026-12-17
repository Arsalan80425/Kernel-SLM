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

    # Load data
    x_block = tl.load(x + block_start + mask, mask=mask)
    y_block = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    # Compute ELU
    y_block = tl.where(x_block > 0, x_block, alpha * (tl.exp(x_block) - 1))
    tl.store(y + block_start, y_block, mask=mask)

class ModelNew(nn.Module):
    def __init__(self, alpha: float = 1.0):
        super(ModelNew, self).__init__()
        self.alpha = alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure input is in BF16
        if x.dtype != torch.bfloat16:
            x = x.to(torch.bfloat16)
        
        # Allocate output
        output = torch.empty_like(x)
        
        # Launch Triton kernel
        n_elements = x.numel()
        grid = (triton.cdiv(n_elements, 128),)
        elu_kernel[grid](x, output, self.alpha, n_elements, 128)
        
        # Cast output back to original dtype
        return output.to(x.dtype)

# Example usage
batch_size = 4096
dim = 393216

def get_inputs():
    x = torch.rand(batch_size, dim, dtype=torch.bfloat16)
    return [x]

def get_init_inputs():
    return [1.0]  # Provide alpha value for initialization