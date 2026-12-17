import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for Softmax
@triton.jit
def softmax_kernel(
    x_ptr,  # pointer to input
    out_ptr,  # pointer to output
    n_elements,  # number of elements
    n_cols,  # number of columns
    BLOCK_SIZE: tl.constexpr,
    dtype: tl.constexpr
):
    # Compute the index
    pid = tl.program_id(axis=0)
    # Compute the offset
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # Load the input
    mask = offset < n_elements
    x = tl.load(x_ptr + offset, mask=mask, dtype=dtype)
    # Compute max
    max_val = tl.max(x)
    # Subtract max
    x -= max_val
    # Compute exp
    x = tl.exp(x)
    # Compute sum
    sum_val = tl.sum(x, axis=0)
    # Normalize
    x /= sum_val
    # Store the result
    tl.store(out_ptr + offset, x, mask=mask)

def softmax(x: torch.Tensor) -> torch.Tensor:
    # Ensure x is contiguous
    x = x.contiguous()
    # Get the shape
    batch_size, num_features = x.shape
    # Allocate output
    out = torch.empty_like(x)
    # Launch the kernel
    num_warps = 4
    grid = (triton.cdiv(num_features, 128),)
    softmax_kernel[grid](
        x,
        out,
        num_features,
        num_features,
        128,
        x.dtype
    )
    return out

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return softmax(x)