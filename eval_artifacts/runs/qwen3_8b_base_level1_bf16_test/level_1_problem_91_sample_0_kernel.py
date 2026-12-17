import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for reverse cumulative sum along a specified dimension
@triton.jit
def reverse_cumsum_kernel(
    x_ptr,  # Pointer to input tensor
    out_ptr,  # Pointer to output tensor
    n_elements,  # Total number of elements
    dim,  # Dimension along which to perform the operation
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    mask = tl.arange(0, BLOCK_SIZE) < n_elements

    # Compute the offset in the dimension
    offset = tl.arange(0, BLOCK_SIZE)
    offset = offset + tl.arange(0, 1) * n_elements

    # Load values
    x = tl.load(x_ptr + offset, mask=mask)
    # Compute cumulative sum in reverse
    cumsum = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for i in range(BLOCK_SIZE):
        cumsum[i] = x[i] + (cumsum[i - 1] if i > 0 else 0)
    # Store results
    tl.store(out_ptr + offset, cumsum, mask=mask)

# Custom model using Triton kernel
class ModelNew(nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        # Ensure input is in BF16
        x = x.to(torch.bfloat16)
        # Get shape and size
        shape = x.shape
        n_elements = x.numel()
        # Allocate output
        out = torch.empty_like(x)
        # Launch kernel
        grid = (triton.cdiv(n_elements, 128),)
        reverse_cumsum_kernel[grid](x, out, n_elements, self.dim, 128)
        return out

# Example usage
batch_size = 32768
input_shape = (32768,)
dim = 1

def get_inputs():
    return [torch.rand(batch_size, *input_shape, dtype=torch.bfloat16)]

def get_init_inputs():
    return [dim]