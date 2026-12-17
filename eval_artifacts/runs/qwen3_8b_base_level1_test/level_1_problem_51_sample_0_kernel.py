import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for argmax
@triton.jit
def argmax_kernel(x, out, dim, stride_x, stride_out, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    mask = block_start < n_elements

    # Load data
    x_block = tl.load(x + block_start, mask=mask, other=-float('inf'))
    idx = tl.arange(0, BLOCK_SIZE)
    max_val = tl.max(x_block, axis=0)
    max_idx = tl.argmax(x_block, axis=0)

    # Write result
    tl.store(out + block_start, max_idx, mask=mask)

def argmax_launcher(x, out, dim, stride_x, stride_out, n_elements):
    # Determine block size
    BLOCK_SIZE = 1024
    num_blocks = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
    argmax_kernel[(num_blocks,)](x, out, dim, stride_x, stride_out, n_elements, BLOCK_SIZE)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure input is contiguous
        x = x.contiguous()
        # Compute output shape
        output_shape = list(x.shape)
        output_shape[self.dim] = 1
        output_shape = tuple(output_shape)
        # Initialize output tensor
        out = torch.empty(output_shape, dtype=x.dtype, device=x.device)
        # Compute strides
        stride_x = x.stride(self.dim)
        stride_out = out.stride(self.dim)
        # Launch kernel
        argmax_launcher(x, out, self.dim, stride_x, stride_out, x.size(self.dim))
        return out