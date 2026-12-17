import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for transposed 1D convolution
@triton.jit
def transposed_conv1d_kernel(
    input_ptr, output_ptr, weight_ptr, bias_ptr,
    in_channels, out_channels, kernel_size, stride, padding, dilation,
    batch_size, length, out_length,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < out_length

    # Load input data
    input = tl.load(input_ptr + offset, mask=mask, other=0.0)
    input = input.to(tl.float32)

    # Compute the weights and bias
    weight = tl.load(weight_ptr + tl.arange(0, kernel_size), other=0.0)
    weight = weight.to(tl.float32)

    # Compute the output
    output = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for i in range(kernel_size):
        start = offset - i
        start = tl.where(start < 0, 0, start)
        start = tl.where(start >= length, length - 1, start)
        input_i = tl.load(input_ptr + start, mask=start < length, other=0.0)
        output += input_i * weight[i]

    # Add bias
    if bias_ptr is not None:
        bias = tl.load(bias_ptr, other=0.0)
        output += bias

    # Store output
    tl.store(output_ptr + offset, output, mask=mask)

# Triton kernel launcher
def transposed_conv1d_launcher(
    input, output, weight, bias,
    in_channels, out_channels, kernel_size, stride, padding, dilation,
    batch_size, length, out_length
):
    # Compute grid size
    grid = (triton.cdiv(out_length, 128),)
    transposed_conv1d_kernel[grid](
        input, output, weight, bias,
        in_channels, out_channels, kernel_size, stride, padding, dilation,
        batch_size, length, out_length,
        BLOCK_SIZE=128
    )

# Custom model class
class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.bias = bias

        # Initialize weights and bias
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size))
        if bias:
            self.bias = nn.Parameter(torch.randn(out_channels))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, in_channels, length = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding
        dilation = self.dilation

        # Compute output length
        out_length = (length - 1) * stride + kernel_size - 2 * padding
        if dilation > 1:
            out_length = (length - 1) * stride + (kernel_size - 1) * dilation + 1

        # Initialize output
        output = torch.empty((batch_size, out_channels, out_length), dtype=x.dtype, device=x.device)

        # Launch kernel
        transposed_conv1d_launcher(
            x, output, self.weight, self.bias,
            in_channels, out_channels, kernel_size, stride, padding, dilation,
            batch_size, length, out_length
        )

        return output