import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for min reduction along a specified dimension
@triton.jit
def min_reduction_kernel(
    x_ptr,  # Pointer to input tensor
    out_ptr,  # Pointer to output tensor
    dim,  # Dimension to reduce over
    N,  # Total number of elements
    BLOCK_SIZE: tl.constexpr,
):
    # Compute the index in the output tensor
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < N

    # Load the input values
    x = tl.load(x_ptr + offset, mask=mask, other=tl.max_value(tl.float32))

    # Compute the min
    min_val = tl.min(x, axis=0)

    # Store the result
    tl.store(out_ptr + pid, min_val)

# Triton kernel launcher
def min_reduction_launcher(x, dim):
    # Get the shape of the input tensor
    shape = x.shape
    total_elements = shape[0] if dim == 0 else shape[1] if dim == 1 else shape[2]

    # Compute the number of blocks needed
    num_blocks = (total_elements + BLOCK_SIZE - 1) // BLOCK_SIZE

    # Allocate output tensor
    output = torch.empty((num_blocks,), dtype=x.dtype, device=x.device)

    # Launch the kernel
    min_reduction_kernel[ num_blocks, BLOCK_SIZE ](
        x, output, dim, total_elements, BLOCK_SIZE
    )

    return output

# Custom model using Triton kernel
class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure input is on the correct device and dtype
        x = x.to(device=x.device, dtype=torch.bfloat16)
        # Launch the min reduction kernel
        result = min_reduction_launcher(x, self.dim)
        # Cast back to original dtype
        return result.to(dtype=x.dtype)

# Example usage
batch_size = 128
dim1 = 4096
dim2 = 4095

def get_inputs():
    x = torch.rand(batch_size, dim1, dim2, dtype=torch.bfloat16, device='cuda')
    return [x]

def get_init_inputs():
    return [1]  # Example, change to desired dimension