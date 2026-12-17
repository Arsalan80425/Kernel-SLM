import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for argmin
@triton.jit
def argmin_kernel(x, out, n_elements, dim, stride_x, stride_out, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    mask = block_start < n_elements

    # Load data
    x_block = tl.load(x + block_start, mask=mask, other=tl.max_value(tl.float32))
    idx_block = tl.arange(0, BLOCK_SIZE)
    idx_block = idx_block + block_start

    # Find min in block
    min_val = tl.min(x_block, axis=0)
    min_idx = tl.where(x_block == min_val, idx_block, tl.max_value(tl.int32))

    # Write result
    tl.store(out + block_start, min_idx, mask=mask)

def argmin(x, dim):
    # Ensure input is contiguous
    x = x.contiguous()
    n_elements = x.shape[dim]
    output_shape = list(x.shape)
    output_shape[dim] = 1
    out = torch.empty(output_shape, dtype=torch.int64, device=x.device)

    # Launch kernel
    grid = (triton.cdiv(n_elements, 128),)
    argmin_kernel[grid](x, out, n_elements, dim, x.stride(dim), out.stride(dim), 128)

    return out

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return argmin(x, self.dim)