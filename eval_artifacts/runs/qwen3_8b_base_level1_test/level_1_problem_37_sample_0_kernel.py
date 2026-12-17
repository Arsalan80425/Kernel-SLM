import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for Frobenius norm normalization
@triton.jit
def frobenius_norm_kernel(x, out, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    mask = block_start + tl.arange(0, BLOCK_SIZE) < n_elements

    # Load data
    x_block = tl.load(x + block_start, mask=mask)
    # Compute squared sum
    sum_sq = tl.sum(x_block * x_block)
    # Store result
    tl.store(out + pid, sum_sq)

# Triton kernel for normalization
@triton.jit
def normalize_kernel(x, out, norm, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    mask = block_start + tl.arange(0, BLOCK_SIZE) < n_elements

    # Load data
    x_block = tl.load(x + block_start, mask=mask)
    # Normalize
    x_norm = x_block / norm
    # Store result
    tl.store(out + pid, x_norm)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        self.norm = None  # Will be computed during forward

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute Frobenius norm
        n_elements = x.numel()
        norm = torch.zeros(1, device=x.device, dtype=x.dtype)
        grid = (triton.cdiv(n_elements, 1024),)
        frobenius_norm_kernel[grid](x, norm, n_elements, 1024)

        # Normalize input
        out = torch.empty_like(x)
        grid = (triton.cdiv(n_elements, 1024),)
        normalize_kernel[grid](x, out, norm, n_elements, 1024)
        return out