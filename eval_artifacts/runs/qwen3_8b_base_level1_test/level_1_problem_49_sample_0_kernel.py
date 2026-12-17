import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl

# Triton kernel for max reduction
@triton.jit
def max_reduction_kernel(x, out, dim, stride, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    mask = tl.where(block_end > n_elements, n_elements - block_start, BLOCK_SIZE)

    # Load data
    x_block = tl.load(x + block_start, mask=mask, other=-float('inf'))
    max_val = tl.max(x_block)
    tl.store(out + pid, max_val)

def max_reduction_launcher(x, out, dim, stride, n_elements):
    # Compute grid size
    grid = (n_elements + 128 - 1) // 128
    max_reduction_kernel[grid, 1](x, out, dim, stride, n_elements, 128)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure input is contiguous
        x = x.contiguous()
        batch_size = x.size(0)
        dim_size = x.size(self.dim)
        output_size = [x.size(i) for i in range(x.dim())]
        output_size[self.dim] = 1
        output = torch.empty(batch_size, *output_size, dtype=x.dtype, device=x.device)

        # Compute strides
        strides = x.stride()
        stride_dim = strides[self.dim]
        n_elements = x.size(self.dim)

        # Launch kernel
        max_reduction_launcher(x, output, self.dim, stride_dim, n_elements)

        return output