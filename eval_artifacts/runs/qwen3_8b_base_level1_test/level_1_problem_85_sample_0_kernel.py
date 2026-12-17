import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for depthwise convolution
triton_kernel_code = """
import triton
import triton.language as tl

@triton.jit
def depthwise_conv_kernel(
    input_ptr, output_ptr,
    input_channels, output_channels,
    kernel_h, kernel_w,
    stride_h, stride_w,
    padding_h, padding_w,
    dilation_h, dilation_w,
    groups,
    BLOCK_SIZE: tl.constexpr,
    N_CTX: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off = pid * N_CTX + tl.arange(0, N_CTX)
    # Compute the position in the input
    input_pos = off + tl.arange(0, N_CTX)
    # Compute the position in the output
    output_pos = input_pos // (output_channels * kernel_h * kernel_w)
    # Compute the position in the input
    input_pos = input_pos % (output_channels * kernel_h * kernel_w)
    # Compute the input channel
    input_channel = input_pos // (kernel_h * kernel_w)
    # Compute the input position
    input_pos = input_pos % (kernel_h * kernel_w)
    # Compute the input height and width
    input_h = input_pos // kernel_w
    input_w = input_pos % kernel_w
    # Compute the output height and width
    output_h = (input_h + padding_h) // stride_h
    output_w = (input_w + padding_w) // stride_w
    # Compute the output position
    output_pos = output_h * output_w + output_w
    # Compute the input offset
    input_offset = input_channel * input_channels * height * width + input_h * width + input_w
    # Load input value
    input_val = tl.load(input_ptr + input_offset)
    # Compute the output value
    output_val = input_val
    # Store output value
    tl.store(output_ptr + output_pos, output_val)

@triton.jit
def depthwise_conv_launch(
    input_ptr, output_ptr,
    input_channels, output_channels,
    kernel_h, kernel_w,
    stride_h, stride_w,
    padding_h, padding_w,
    dilation_h, dilation_w,
    groups,
    BLOCK_SIZE: tl.constexpr,
    N_CTX: tl.constexpr
):
    # Compute the number of blocks
    num_blocks = (output_channels * kernel_h * kernel_w + BLOCK_SIZE - 1) // BLOCK_SIZE
    # Launch the kernel
    depthwise_conv_kernel[ num_blocks, BLOCK_SIZE ](
        input_ptr, output_ptr,
        input_channels, output_channels,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        dilation_h, dilation_w,
        groups,
        BLOCK_SIZE,
        N_CTX
    )
"""

# Load the Triton kernel
triton_kernel = triton.jit(triton_kernel_code)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size_h: int, kernel_size_w: int, stride_h: int = 1, stride_w: int = 1, padding_h: int = 0, padding_w: int = 0, dilation_h: int = 1, dilation_w: int = 1, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size_h = kernel_size_h
        self.kernel_size_w = kernel_size_w
        self.stride_h = stride_h
        self.stride_w = stride_w
        self.padding_h = padding_h
        self.padding_w = padding_w
        self.dilation_h = dilation_h
        self.dilation_w = dilation_w
        self.groups = groups
        self.bias = bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure input is contiguous
        x = x.contiguous()
        batch_size, in_channels, height, width = x.shape
        out_channels = self.out_channels
        kernel_h = self.kernel_size_h
        kernel_w = self.kernel_size_w
        stride_h = self.stride_h
        stride_w = self.stride_w
        padding_h = self.padding_h
        padding_w = self.padding_w
        dilation_h = self.dilation_h
        dilation_w = self.dilation_w
        groups = self.groups

        # Compute output dimensions
        out_h = (height + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) // stride_h + 1
        out_w = (width + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) // stride_w + 1

        # Allocate output tensor
        output = torch.empty((batch_size, out_channels, out_h, out_w), dtype=x.dtype, device=x.device)

        # Launch Triton kernel
        grid = (out_channels * kernel_h * kernel_w + 256 - 1) // 256
        triton_kernel(
            x, output,
            in_channels, out_channels,
            kernel_h, kernel_w,
            stride_h, stride_w,
            padding_h, padding_w,
            dilation_h, dilation_w,
            groups,
            256,
            out_channels * kernel_h * kernel_w
        )

        return output