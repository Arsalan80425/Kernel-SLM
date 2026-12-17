import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl

# Triton kernel for Conv2d with Mish activation
@triton.jit
def mish_kernel(
    in_ptr, out_ptr,
    in_channels, out_channels, kernel_size,
    height, width, batch_size,
    stride, padding,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position within the block
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    block_mask = tl.arange(0, BLOCK_SIZE) < height

    # Compute the offset for the current block
    offset = tl.arange(0, BLOCK_SIZE)
    offset = offset + block_start
    offset = offset * out_channels + tl.arange(0, out_channels)
    offset = offset * width + tl.arange(0, width)
    offset = offset * in_channels + tl.arange(0, in_channels)
    offset = offset * batch_size + tl.arange(0, batch_size)

    # Load input data
    in_data = tl.load(in_ptr + offset, mask=block_mask, other=0.0)
    in_data = in_data * (tl.tanh(in_data * (in_data + 3.0)) / 6.0)
    tl.store(out_ptr + offset, in_data, mask=block_mask)

# Triton kernel for Conv2d
@triton.jit
def conv2d_kernel(
    in_ptr, out_ptr,
    in_channels, out_channels, kernel_size,
    height, width, batch_size,
    stride, padding,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position within the block
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    block_mask = tl.arange(0, BLOCK_SIZE) < height

    # Compute the offset for the current block
    offset = tl.arange(0, BLOCK_SIZE)
    offset = offset + block_start
    offset = offset * out_channels + tl.arange(0, out_channels)
    offset = offset * width + tl.arange(0, width)
    offset = offset * in_channels + tl.arange(0, in_channels)
    offset = offset * batch_size + tl.arange(0, batch_size)

    # Load input data
    in_data = tl.load(in_ptr + offset, mask=block_mask, other=0.0)

    # Compute the convolution
    out_data = tl.sum(in_data * tl.arange(0, kernel_size), axis=1)
    tl.store(out_ptr + offset, out_data, mask=block_mask)

# Triton kernel for Mish activation
@triton.jit
def mish_activation_kernel(
    in_ptr, out_ptr,
    height, width, batch_size,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position within the block
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    block_mask = tl.arange(0, BLOCK_SIZE) < height

    # Compute the offset for the current block
    offset = tl.arange(0, BLOCK_SIZE)
    offset = offset + block_start
    offset = offset * width + tl.arange(0, width)
    offset = offset * batch_size + tl.arange(0, batch_size)

    # Load input data
    in_data = tl.load(in_ptr + offset, mask=block_mask, other=0.0)
    in_data = in_data * (tl.tanh(in_data * (in_data + 3.0)) / 6.0)
    tl.store(out_ptr + offset, in_data, mask=block_mask)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = 1
        self.padding = 1

    def forward(self, x):
        # Conv2d
        in_channels = self.in_channels
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        height, width = x.shape[2], x.shape[3]
        batch_size = x.shape[0]

        # Allocate output
        output = torch.empty_like(x)

        # Launch Conv2d kernel
        grid = (triton.cdiv(height, 16),)
        conv2d_kernel[grid](
            x, output,
            in_channels, out_channels, kernel_size,
            height, width, batch_size,
            self.stride, self.padding,
            BLOCK_SIZE=16
        )

        # Mish activation
        grid = (triton.cdiv(height, 16),)
        mish_activation_kernel[grid](
            output, output,
            height, width, batch_size,
            BLOCK_SIZE=16
        )

        return output