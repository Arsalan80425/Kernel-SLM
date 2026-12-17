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
    x_block = tl.load(x + block_start, mask=mask)
    max_val = tl.max(x_block, axis=0)
    max_idx = tl.argmax(x_block, axis=0)

    # Store result
    out_block = tl.where(tl.arange(0, BLOCK_SIZE) < n_elements, max_idx, -1)
    tl.store(out + block_start, out_block, mask=mask)

def argmax_launcher(x, dim, out):
    n_elements = x.shape[0] if dim == 0 else x.shape[1] if dim == 1 else x.shape[2]
    num_warps = 4
    block_size = 1024
    grid = (triton.cdiv(n_elements, block_size),)
    argmax_kernel[grid, num_warps](x, out, dim, x.stride(0), out.stride(0), n_elements, block_size)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure input is in BF16
        x = x.to(torch.bfloat16)
        # Create output tensor
        output_shape = list(x.shape)
        output_shape[self.dim] = 1
        out = torch.empty(output_shape, dtype=torch.int64, device=x.device)
        # Launch kernel
        argmax_launcher(x, self.dim, out)
        return out