import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 3D transposed convolution
@triton.jit
def conv_transpose3d_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels,
    kernel_size_d, kernel_size_h, kernel_size_w,
    stride_d, stride_h, stride_w,
    padding_d, padding_h, padding_w,
    output_padding_d, output_padding_h, output_padding_w,
    groups,
    BLOCK_SIZE: tl.constexpr,
    num_warps: tl.constexpr,
    num_stages: tl.constexpr
):
    # Compute output dimensions
    batch_size = tl.load(output_ptr + 0)
    out_depth = tl.load(output_ptr + 1)
    out_height = tl.load(output_ptr + 2)
    out_width = tl.load(output_ptr + 3)

    # Compute input dimensions
    in_depth = tl.load(input_ptr + 0)
    in_height = tl.load(input_ptr + 1)
    in_width = tl.load(input_ptr + 2)

    # Compute output indices
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE
    mask = tl.arange(0, BLOCK_SIZE) < out_depth * out_height * out_width

    # Compute input indices
    d = tl.arange(0, BLOCK_SIZE // (out_height * out_width))
    h = tl.arange(0, BLOCK_SIZE // out_width)
    w = tl.arange(0, BLOCK_SIZE % out_width)

    # Compute output indices
    out_d = d + padding_d
    out_h = h + padding_h
    out_w = w + padding_w

    # Compute input indices
    in_d = (out_d - padding_d) // stride_d
    in_h = (out_h - padding_h) // stride_h
    in_w = (out_w - padding_w) // stride_w

    # Compute output indices
    out_d = out_d * out_height * out_width + out_h * out_width + out_w
    out_d = out_d + offset

    # Compute input indices
    in_d = in_d * in_height * in_width + in_h * in_width + in_w
    in_d = in_d + offset

    # Load input
    input_val = tl.load(input_ptr + in_d, mask=mask, other=0.0)

    # Compute output
    output_val = input_val * 2.0

    # Store output
    tl.store(output_ptr + out_d, output_val, mask=mask)

# Triton kernel launcher
def conv_transpose3d_launcher(
    input, output,
    in_channels, out_channels,
    kernel_size, stride, padding,
    output_padding, groups,
    BLOCK_SIZE=128,
    num_warps=4,
    num_stages=4
):
    # Compute output dimensions
    batch_size = input.shape[0]
    in_depth = input.shape[2]
    in_height = input.shape[3]
    in_width = input.shape[4]

    out_depth = (in_depth - 1) * stride[0] + kernel_size[0] - 2 * padding[0] + output_padding[0]
    out_height = (in_height - 1) * stride[1] + kernel_size[1] - 2 * padding[1] + output_padding[1]
    out_width = (in_width - 1) * stride[2] + kernel_size[2] - 2 * padding[2] + output_padding[2]

    # Allocate output
    output = torch.empty((batch_size, out_channels, out_depth, out_height, out_width), dtype=input.dtype, device=input.device)

    # Launch kernel
    grid = (out_depth * out_height * out_width + BLOCK_SIZE - 1) // BLOCK_SIZE
    conv_transpose3d_kernel[grid, num_warps, num_stages](
        input, output,
        in_channels, out_channels,
        kernel_size[0], kernel_size[1], kernel_size[2],
        stride[0], stride[1], stride[2],
        padding[0], padding[1], padding[2],
        output_padding[0], output_padding[1], output_padding[2],
        groups,
        BLOCK_SIZE,
        num_warps,
        num_stages
    )

    return output

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), output_padding: tuple = (0, 0, 0), groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.groups = groups
        self.bias = bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Perform 3D transposed convolution
        output = conv_transpose3d_launcher(
            x, torch.empty_like(x),
            self.in_channels, self.out_channels,
            self.kernel_size, self.stride, self.padding,
            self.output_padding, self.groups
        )
        return output