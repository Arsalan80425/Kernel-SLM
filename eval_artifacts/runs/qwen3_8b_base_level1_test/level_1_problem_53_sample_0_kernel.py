import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl

# Triton kernel for min reduction
@triton.jit
def min_reduction_kernel(x, out, dim, stride_x, stride_out, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    mask = tl.where(block_end > n_elements, n_elements - block_start, BLOCK_SIZE)

    # Load data
    x_block = tl.load(x + block_start, mask=mask, other=tl.max_value(tl.float32))
    min_val = tl.reduce(x_block, axis=0, fn=tl.minimum)
    tl.store(out + pid, min_val)

def min_reduction_launcher(x, out, dim, stride_x, stride_out, n_elements):
    # Compute grid size
    grid = (triton.cdiv(n_elements, 128),)
    min_reduction_kernel[grid](x, out, dim, stride_x, stride_out, n_elements, 128)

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
        output = torch.empty(output_size, dtype=x.dtype, device=x.device)

        # Compute strides
        stride_x = x.stride(self.dim)
        stride_out = output.stride(self.dim)

        # Launch kernel
        n_elements = x.size(self.dim)
        min_reduction_launcher(x, output, self.dim, stride_x, stride_out, n_elements)

        return output