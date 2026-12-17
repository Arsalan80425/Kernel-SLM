import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for convolution
@triton.jit
def conv_kernel(
    in_channels,
    out_channels,
    kernel_size,
    stride,
    padding,
    dilation,
    input_ptr,
    weight_ptr,
    bias_ptr,
    output_ptr,
    input_stride,
    weight_stride,
    bias_stride,
    output_stride,
    num_batches,
    num_heights,
    num_widths,
    num_channels,
    num_kernels,
    num_kernel_heights,
    num_kernel_widths,
    BLOCK_SIZE: tl.constexpr,
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # Compute the position in the input
    input_pos = offset + tl.arange(0, BLOCK_SIZE)
    # Compute the position in the weight
    weight_pos = tl.arange(0, BLOCK_SIZE)
    # Compute the position in the output
    output_pos = input_pos
    # Compute the input and weight indices
    input_idx = input_pos
    weight_idx = weight_pos
    # Compute the output index
    output_idx = output_pos
    # Load input and weight
    input_val = tl.load(input_ptr + input_idx, mask=input_idx < num_channels * num_heights * num_widths, other=0.0)
    weight_val = tl.load(weight_ptr + weight_idx, mask=weight_idx < in_channels * num_kernel_heights * num_kernel_widths, other=0.0)
    # Compute the output
    output_val = input_val * weight_val
    # Store the output
    tl.store(output_ptr + output_idx, output_val, mask=output_idx < out_channels * num_heights * num_widths)

# Triton kernel for scaling
@triton.jit
def scale_kernel(
    input_ptr,
    scale_factor,
    output_ptr,
    input_stride,
    output_stride,
    num_batches,
    num_heights,
    num_widths,
    num_channels,
    BLOCK_SIZE: tl.constexpr,
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # Compute the position in the input
    input_pos = offset + tl.arange(0, BLOCK_SIZE)
    # Compute the position in the output
    output_pos = input_pos
    # Load input
    input_val = tl.load(input_ptr + input_pos, mask=input_pos < num_channels * num_heights * num_widths, other=0.0)
    # Scale
    output_val = input_val * scale_factor
    # Store the output
    tl.store(output_ptr + output_pos, output_val, mask=output_pos < num_channels * num_heights * num_widths)

# Triton kernel for min along channel dimension
@triton.jit
def min_kernel(
    input_ptr,
    output_ptr,
    input_stride,
    output_stride,
    num_batches,
    num_heights,
    num_widths,
    num_channels,
    BLOCK_SIZE: tl.constexpr,
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # Compute the position in the input
    input_pos = offset + tl.arange(0, BLOCK_SIZE)
    # Compute the position in the output
    output_pos = offset
    # Load input
    input_val = tl.load(input_ptr + input_pos, mask=input_pos < num_channels * num_heights * num_widths, other=0.0)
    # Compute min
    output_val = tl.min(input_val)
    # Store the output
    tl.store(output_ptr + output_pos, output_val, mask=output_pos < num_heights * num_widths)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scale_factor):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.scale_factor = scale_factor
        self.stride = 1
        self.padding = (kernel_size - 1) // 2
        self.dilation = 1

    def forward(self, x):
        # Convolution
        input_shape = x.shape
        batch_size, in_channels, height, width = input_shape
        output_height = (height + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1
        output_width = (width + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1
        output_shape = (batch_size, self.out_channels, output_height, output_width)
        output = torch.empty(output_shape, dtype=x.dtype, device=x.device)
        # Launch convolution kernel
        grid = (output_shape[0] * output_shape[1] + BLOCK_SIZE - 1) // BLOCK_SIZE
        conv_kernel[grid, ](
            self.in_channels,
            self.out_channels,
            self.kernel_size,
            self.stride,
            self.padding,
            self.dilation,
            x.data_ptr(),
            None,  # weight_ptr
            None,  # bias_ptr
            output.data_ptr(),
            x.stride(0),
            x.stride(1),
            x.stride(2),
            x.stride(3),
            batch_size,
            height,
            width,
            in_channels,
            self.out_channels,
            self.kernel_size,
            self.kernel_size,
            output_height,
            BLOCK_SIZE
        )
        # Scale
        output = output * self.scale_factor
        # Min along channel dimension
        output_shape = output.shape
        batch_size, out_channels, height, width = output_shape
        output = torch.empty((batch_size, 1, height, width), dtype=x.dtype, device=x.device)
        grid = (output_shape[0] * output_shape[1] + BLOCK_SIZE - 1) // BLOCK_SIZE
        min_kernel[grid, ](
            output.data_ptr(),
            output.data_ptr(),
            output.stride(0),
            output.stride(1),
            batch_size,
            height,
            width,
            out_channels,
            BLOCK_SIZE
        )
        return output