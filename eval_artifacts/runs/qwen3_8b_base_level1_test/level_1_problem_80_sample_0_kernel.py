import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 2D convolution
@triton.jit
def conv2d_kernel(
    input_ptr, weight_ptr, output_ptr,
    input_channels, output_channels, kernel_h, kernel_w,
    stride_h, stride_w, padding_h, padding_w, dilation_h, dilation_w,
    batch_size, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off_h = pid // (width // BLOCK_SIZE)
    off_w = pid % (width // BLOCK_SIZE)
    h = off_h * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    w = off_w * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # Compute the input indices
    input_h = h * stride_h - padding_h
    input_w = w * stride_w - padding_w
    input_h = input_h + tl.arange(0, kernel_h) * dilation_h
    input_w = input_w + tl.arange(0, kernel_w) * dilation_w

    # Load weights
    weight = tl.load(weight_ptr + tl.arange(0, output_channels) * input_channels * kernel_h * kernel_w + tl.arange(0, kernel_h) * kernel_w + tl.arange(0, kernel_w), None)

    # Initialize output
    output = tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=tl.float32)

    # Compute the convolution
    for c in range(input_channels):
        input_idx = (input_h * width + input_w) * input_channels + c
        input_val = tl.load(input_ptr + input_idx, None)
        output += input_val * weight[c]

    # Store output
    output_ptr = output_ptr + off_h * width * output_channels + off_w * output_channels
    tl.store(output_ptr, output, None)

# Custom model with Triton kernel
class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: tuple = (0, 0), dilation: tuple = (1, 1), bias: bool = False):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.bias = bias

        # Initialize weights and bias
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, *kernel_size))
        if bias:
            self.bias = nn.Parameter(torch.randn(out_channels))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, in_channels, height, width = x.shape
        out_channels, _, kernel_h, kernel_w = self.weight.shape
        stride_h, stride_w = self.stride, self.stride
        padding_h, padding_w = self.padding
        dilation_h, dilation_w = self.dilation

        # Compute output dimensions
        out_h = (height + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) // stride_h + 1
        out_w = (width + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) // stride_w + 1

        # Allocate output
        output = torch.empty((batch_size, out_channels, out_h, out_w), dtype=x.dtype, device=x.device)

        # Launch Triton kernel
        grid = (out_w * out_h,)
        conv2d_kernel[grid](
            x.data_ptr(), self.weight.data_ptr(), output.data_ptr(),
            self.in_channels, self.out_channels, kernel_h, kernel_w,
            self.stride, self.stride, self.padding[0], self.padding[1], self.dilation[0], self.dilation[1],
            batch_size, height, width,
            BLOCK_SIZE=64
        )

        # Add bias if needed
        if self.bias is not None:
            output += self.bias.view(1, -1, 1, 1)

        return output