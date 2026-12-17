import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 2D convolution
@triton.jit
def conv2d_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, kernel_h, kernel_w,
    stride_h, stride_w, padding_h, padding_w,
    dilation_h, dilation_w,
    batch_size, height, width,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off_h = tl.arange(0, BLOCK_SIZE)
    off_w = tl.arange(0, BLOCK_SIZE)
    off_b = pid // (height * width)
    off_h = (pid // width) % height
    off_w = pid % width

    # Compute the input indices
    input_h = off_h + padding_h
    input_w = off_w + padding_w
    input_h += (tl.arange(0, GROUP_SIZE) * dilation_h)[:, None]
    input_w += (tl.arange(0, GROUP_SIZE) * dilation_w)[None, :]

    # Compute the output indices
    output_h = off_h // stride_h
    output_w = off_w // stride_w

    # Load input data
    input_data = tl.load(input_ptr + (off_b * in_channels * height * width + off_h * width + off_w), 
                        shape=(GROUP_SIZE, BLOCK_SIZE), 
                        mask=(input_h < height + padding_h) & (input_w < width + padding_w), 
                        other=0.0)

    # Perform convolution
    output = tl.sum(input_data * tl.load(output_ptr + (off_b * out_channels * height * width + output_h * width + output_w), 
                                         shape=(GROUP_SIZE, BLOCK_SIZE), 
                                         mask=(output_h < height) & (output_w < width), 
                                         other=0.0), axis=0)

    # Store output
    tl.store(output_ptr + (off_b * out_channels * height * width + output_h * width + output_w), output)

# Custom model using Triton kernel
class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_h, self.kernel_w = kernel_size
        self.stride_h, self.stride_w = stride, stride
        self.padding_h, self.padding_w = padding, padding
        self.dilation_h, self.dilation_w = dilation, dilation
        self.groups = groups
        self.bias = bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, in_channels, height, width = x.shape
        out_channels = self.out_channels
        kernel_h, kernel_w = self.kernel_h, self.kernel_w
        stride_h, stride_w = self.stride_h, self.stride_w
        padding_h, padding_w = self.padding_h, self.padding_w
        dilation_h, dilation_w = self.dilation_h, self.dilation_w
        groups = self.groups

        # Compute output dimensions
        out_h = (height + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) // stride_h + 1
        out_w = (width + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) // stride_w + 1

        # Allocate output tensor
        output = torch.empty((batch_size, out_channels, out_h, out_w), dtype=x.dtype, device=x.device)

        # Launch Triton kernel
        grid = (out_h * out_w,)
        conv2d_kernel[grid](
            x, output,
            self.in_channels, self.out_channels, kernel_h, kernel_w,
            self.stride_h, self.stride_w, self.padding_h, self.padding_w,
            self.dilation_h, self.dilation_w,
            batch_size, height, width,
            BLOCK_SIZE=32,
            GROUP_SIZE=groups
        )

        return output