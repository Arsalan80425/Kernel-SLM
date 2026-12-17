import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 3D convolution
@triton.jit
def conv3d_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, kernel_size,
    stride, padding,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE
    # Compute the position in the input
    input_pos = offset + tl.arange(0, BLOCK_SIZE)
    # Compute the position in the output
    output_pos = input_pos // (out_channels * kernel_size * kernel_size * kernel_size)
    # Compute the position in the input
    input_pos = input_pos % (out_channels * kernel_size * kernel_size * kernel_size)
    # Compute the input channel
    input_channel = input_pos // (kernel_size * kernel_size * kernel_size)
    # Compute the input position in the kernel
    input_pos = input_pos % (kernel_size * kernel_size * kernel_size)
    # Compute the input position in the kernel
    input_z = input_pos // (kernel_size * kernel_size)
    input_y = (input_pos % (kernel_size * kernel_size)) // kernel_size
    input_x = input_pos % kernel_size
    # Compute the output position
    output_z = (output_pos // (out_channels * kernel_size * kernel_size)) // kernel_size
    output_y = (output_pos // (out_channels * kernel_size)) % kernel_size
    output_x = output_pos % kernel_size
    # Compute the input position
    input_z = input_z + output_z * stride
    input_y = input_y + output_y * stride
    input_x = input_x + output_x * stride
    # Compute the input position
    input_z = input_z + padding
    input_y = input_y + padding
    input_x = input_x + padding
    # Compute the input position
    input_pos = input_z * (in_channels * kernel_size * kernel_size) + input_y * (in_channels * kernel_size) + input_x * in_channels + input_channel
    # Load input
    input_val = tl.load(input_ptr + input_pos)
    # Compute output
    output_val = input_val
    # Store output
    tl.store(output_ptr + output_pos, output_val)

# Triton kernel for Mish activation
@triton.jit
def mish_kernel(
    input_ptr, output_ptr,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE
    input_pos = offset + tl.arange(0, BLOCK_SIZE)
    input_val = tl.load(input_ptr + input_pos)
    output_val = input_val * torch.tanh(torch.nn.functional.softplus(input_val))
    tl.store(output_ptr + input_pos, output_val)

# Triton kernel for Tanh activation
@triton.jit
def tanh_kernel(
    input_ptr, output_ptr,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE
    input_pos = offset + tl.arange(0, BLOCK_SIZE)
    input_val = tl.load(input_ptr + input_pos)
    output_val = torch.tanh(input_val)
    tl.store(output_ptr + input_pos, output_val)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x):
        # Compute the output shape
        batch_size, in_channels, D, H, W = x.shape
        out_D = (D + 2 * self.padding - self.kernel_size) // self.stride + 1
        out_H = (H + 2 * self.padding - self.kernel_size) // self.stride + 1
        out_W = (W + 2 * self.padding - self.kernel_size) // self.stride + 1
        output_shape = (batch_size, self.out_channels, out_D, out_H, out_W)
        
        # Allocate output tensor
        output = torch.empty(output_shape, dtype=x.dtype, device=x.device)
        
        # Launch convolution kernel
        num_blocks = (self.out_channels * self.kernel_size * self.kernel_size * self.kernel_size + 1) // 16
        grid = (num_blocks,)
        conv3d_kernel[grid](
            x.data_ptr(), output.data_ptr(),
            self.in_channels, self.out_channels, self.kernel_size,
            self.stride, self.padding,
            16, 1
        )
        
        # Launch Mish activation kernel
        num_blocks = (output.numel() + 15) // 16
        grid = (num_blocks,)
        mish_kernel[grid](
            output.data_ptr(), output.data_ptr(),
            16
        )
        
        # Launch Tanh activation kernel
        num_blocks = (output.numel() + 15) // 16
        grid = (num_blocks,)
        tanh_kernel[grid](
            output.data_ptr(), output.data_ptr(),
            16
        )
        
        return output