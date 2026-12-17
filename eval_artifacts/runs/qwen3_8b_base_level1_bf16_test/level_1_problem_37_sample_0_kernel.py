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
    x_block = tl.load(x + block_start, mask=mask, dtype=tl.float32)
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
    x_block = tl.load(x + block_start, mask=mask, dtype=tl.float32)
    # Normalize
    x_norm = x_block / norm
    # Store result
    tl.store(out + pid, x_norm)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        self.register_buffer('norm', torch.tensor(0.0, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute Frobenius norm using Triton kernel
        n_elements = x.numel()
        norm = torch.zeros(1, dtype=torch.float32, device=x.device)
        grid = (triton.cdiv(n_elements, 128),)
        frobenius_norm_kernel[grid](x, norm, n_elements, 128)
        self.norm = norm.item()

        # Normalize using Triton kernel
        out = torch.empty_like(x, dtype=torch.float32)
        grid = (triton.cdiv(n_elements, 128),)
        normalize_kernel[grid](x, out, self.norm, n_elements, 128)

        # Cast back to original dtype
        return out.to(x.dtype)