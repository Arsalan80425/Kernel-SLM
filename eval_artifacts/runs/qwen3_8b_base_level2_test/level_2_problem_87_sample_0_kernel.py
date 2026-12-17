import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for convolution
@triton.jit
def conv_kernel(
    in_ptr, out_ptr,
    in_channels, out_channels, kernel_size,
    stride, padding,
    batch_size, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position within the block
    pid = tl.program_id(axis=0)
    block_id = pid // (height * width)
    block_h = (pid // width) % height
    block_w = pid % width

    # Compute the offset in the output
    out_h = block_h
    out_w = block_w
    out_idx = out_h * width + out_w
    out_offset = out_idx * out_channels
    out_ptr_base = out_offset + tl.arange(0, BLOCK_SIZE)
    out_ptr = out_ptr + out_offset

    # Compute the input offset
    in_offset = 0
    for i in range(kernel_size):
        for j in range(kernel_size):
            in_h = block_h + i - kernel_size // 2
            in_w = block_w + j - kernel_size // 2
            if in_h < 0 or in_h >= height or in_w < 0 or in_w >= width:
                continue
            in_offset += (in_h * width + in_w) * in_channels

    # Load input values
    in_ptr_base = in_ptr + in_offset
    in_values = tl.load(in_ptr_base + tl.arange(0, BLOCK_SIZE), mask=tl.arange(0, BLOCK_SIZE) < in_channels, other=0.0)

    # Apply convolution (simplified for demonstration)
    out_values = tl.sum(in_values, axis=0)
    tl.store(out_ptr, out_values)

# Triton kernel for Mish activation
@triton.jit
def mish_kernel(
    in_ptr, out_ptr,
    batch_size, in_channels, height, width,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    block_id = pid // (height * width)
    block_h = (pid // width) % height
    block_w = pid % width

    in_offset = block_h * width + block_w
    in_offset = in_offset * in_channels
    in_ptr_base = in_ptr + in_offset
    in_values = tl.load(in_ptr_base + tl.arange(0, BLOCK_SIZE), mask=tl.arange(0, BLOCK_SIZE) < in_channels, other=0.0)

    # Mish activation: x * tanh(ln(1 + exp(x)))
    x = in_values
    x_exp = tl.exp(x)
    x_ln = tl.log(1.0 + x_exp)
    x_tanh = tl.tanh(x_ln)
    out_values = x * x_tanh
    tl.store(out_ptr + in_offset, out_values)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, subtract_value_1, subtract_value_2):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.subtract_value_1 = subtract_value_1
        self.subtract_value_2 = subtract_value_2

    def forward(self, x):
        # Convolution
        batch_size, in_channels, height, width = x.shape
        out_height = (height + 2 * self.padding - self.kernel_size) // self.stride + 1
        out_width = (width + 2 * self.padding - self.kernel_size) // self.stride + 1
        out_shape = (batch_size, self.out_channels, out_height, out_width)

        # Allocate output
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        # Launch convolution kernel
        grid = (out_height * out_width,)
        conv_kernel[grid](
            x, out,
            self.in_channels, self.out_channels, self.kernel_size,
            1, 1,  # stride and padding
            batch_size, height, width,
            BLOCK_SIZE=16
        )

        # Subtract values
        out = out - self.subtract_value_1
        out = out - self.subtract_value_2

        # Mish activation
        grid = (out_height * out_width,)
        mish_kernel[grid](
            out, out,
            batch_size, self.out_channels, out_height, out_width,
            BLOCK_SIZE=16
        )

        return out