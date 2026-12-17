import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl

# Triton kernel for mean reduction
@triton.jit
def mean_reduction_kernel(x, out, dim, N, M, stride_x, stride_out, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < N

    # Load data
    x_block = tl.load(x + offset, mask=mask, other=0.0)
    sum_val = tl.sum(x_block)
    count = tl.sum(tl.where(mask, tl.ones_like(x_block), 0.0))
    mean = sum_val / count

    # Store result
    out[pid] = mean

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure input is contiguous
        x = x.contiguous()
        # Get dimensions
        N = x.size(self.dim)
        M = x.size(0) // N
        # Output shape
        output_shape = list(x.shape)
        output_shape[self.dim] = 1
        output_shape = tuple(output_shape)
        # Output tensor
        out = torch.empty((N,), dtype=x.dtype, device=x.device)
        # Launch kernel
        grid = (triton.cdiv(N, 1024),)
        mean_reduction_kernel[grid](x, out, self.dim, N, M, x.stride(self.dim), out.stride(0), 1024)
        # Reshape output
        return out.view(output_shape)