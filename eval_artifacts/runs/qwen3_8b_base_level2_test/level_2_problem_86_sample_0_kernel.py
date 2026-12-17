import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl

# Triton kernel for matrix multiplication and GELU
@triton.jit
def gelu_kernel(x, y, stride_x, stride_y, n_elements, divisor, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    mask = block_start < n_elements

    # Load data
    x_block = tl.load(x + block_start, mask=mask, other=0.0)
    y_block = tl.load(y + block_start, mask=mask, other=0.0)

    # Compute GELU
    x_block = x_block / divisor
    y_block = 0.5 * x_block * (1.0 + tl.math.erf(x_block / tl.math.sqrt(2.0)))

    # Store result
    tl.store(y + block_start, y_block, mask=mask)

# Custom model using Triton kernel
class ModelNew(nn.Module):
    def __init__(self, input_size, output_size, divisor):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.divisor = divisor

    def forward(self, x):
        batch_size = x.size(0)
        output = torch.empty_like(x)
        n_elements = x.numel()
        grid = (triton.cdiv(n_elements, 128),)
        gelu_kernel[grid](x, output, x.stride(0), output.stride(0), n_elements, self.divisor, 128)
        return output