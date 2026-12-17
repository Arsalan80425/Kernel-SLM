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

    # Load data
    x_block = tl.load(x + block_start, mask=mask, dtype=tl.bfloat16)
    x_cubed = tl.math.pow(x_block, 3.0)
    x_cubed_scaled = x_cubed * 0.044715
    x_plus_cubed = x_block + x_cubed_scaled
    sqrt_2_over_pi = tl.math.sqrt(2.0 / tl.math.pi)
    x_scaled = x_plus_cubed * sqrt_2_over_pi
    tanh_x_scaled = tl.math.tanh(x_scaled)
    out_block = x_block * 0.5 * (1.0 + tanh_x_scaled)

    # Store result
    tl.store(out + block_start, out_block, mask=mask)

def gelu(x):
    n_elements = x.numel()
    BLOCK_SIZE = 128
    num_blocks = triton.cdiv(n_elements, BLOCK_SIZE)
    out = torch.empty_like(x)
    gelu_kernel[(num_blocks,)](x, out, n_elements, BLOCK_SIZE)
    return out

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x):
        return gelu(x)