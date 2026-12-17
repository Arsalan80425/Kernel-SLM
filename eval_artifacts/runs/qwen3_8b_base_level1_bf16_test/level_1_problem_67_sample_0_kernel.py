import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 1D convolution
@triton.jit
def conv1d_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, kernel_size,
    stride, padding, dilation,
    batch_size, length, out_length,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    dtype: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < out_length

    # Compute the input indices
    input_idx = offset + tl.arange(0, GROUP_SIZE) * in_channels
    input_idx = input_idx + tl.arange(0, kernel_size) * stride
    input_idx = input_idx + tl.arange(0, out_channels) * out_channels * length

    # Load input values
    input_vals = tl.load(input_ptr + input_idx, mask=mask, other=0.0)

    # Apply convolution
    output_vals = tl.sum(input_vals, axis=1)

    # Store output values
    output_idx = offset + tl.arange(0, out_channels) * out_channels * length
    tl.store(output_ptr + output_idx, output_vals, mask=mask)

# Triton kernel launcher
def conv1d_launcher(
    input, output,
    in_channels, out_channels, kernel_size,
    stride, padding, dilation,
    batch_size, length, out_length,
    BLOCK_SIZE=128,
    GROUP_SIZE=1
):
    num_warps = 4
    grid = (triton.cdiv(out_length, BLOCK_SIZE),)
    conv1d_kernel[grid, num_warps](
        input, output,
        in_channels, out_channels, kernel_size,
        stride, padding, dilation,
        batch_size, length, out_length,
        BLOCK_SIZE, GROUP_SIZE,
        input.dtype
    )

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.bias = bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute output length
        length = x.shape[2]
        out_length = (length + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1

        # Initialize output
        output = torch.empty((x.shape[0], self.out_channels, out_length), dtype=x.dtype, device=x.device)

        # Launch Triton kernel
        conv1d_launcher(
            x, output,
            self.in_channels, self.out_channels, self.kernel_size,
            self.stride, self.padding, self.dilation,
            x.shape[0], x.shape[2], out_length
        )

        return output