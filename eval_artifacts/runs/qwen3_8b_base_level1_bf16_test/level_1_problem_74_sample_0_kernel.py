import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for transposed 1D convolution
@triton.jit
def conv_transpose_1d_kernel(
    input_ptr, output_ptr, weight_ptr, bias_ptr,
    in_channels, out_channels, kernel_size, stride, padding, dilation,
    batch_size, length, out_length,
    BLOCK_SIZE: tl.constexpr,
    dtype: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < out_length

    # Load input
    input = tl.load(input_ptr + offset, mask=mask, dtype=dtype)
    input = input.to(tl.float32)

    # Compute the weights and biases
    weight = tl.load(weight_ptr + tl.arange(0, kernel_size), dtype=dtype)
    weight = weight.to(tl.float32)
    if bias_ptr is not None:
        bias = tl.load(bias_ptr, dtype=dtype)
        bias = bias.to(tl.float32)

    # Compute the output
    output = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for i in range(kernel_size):
        start = offset - i
        start = tl.maximum(start, 0)
        start = tl.minimum(start, length - 1)
        input_i = tl.load(input_ptr + start, mask=start < length, dtype=dtype)
        input_i = input_i.to(tl.float32)
        output += input_i * weight[i]

    if bias_ptr is not None:
        output += bias

    # Cast back to original dtype
    output = output.to(dtype)
    tl.store(output_ptr + offset, output, mask=mask)

# Triton kernel launcher
def conv_transpose_1d_launcher(
    input, output, weight, bias,
    in_channels, out_channels, kernel_size, stride, padding, dilation,
    batch_size, length, out_length,
    dtype
):
    num_warps = 4
    num_stages = 3
    grid = (triton.cdiv(out_length, 128),)
    conv_transpose_1d_kernel[grid, num_warps, num_stages](
        input, output, weight, bias,
        in_channels, out_channels, kernel_size, stride, padding, dilation,
        batch_size, length, out_length,
        128,
        dtype
    )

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
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, dtype=torch.bfloat16))
        if bias:
            self.bias = nn.Parameter(torch.randn(out_channels, dtype=torch.bfloat16))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, in_channels, length = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding
        dilation = self.dilation
        bias = self.bias

        # Compute output length
        out_length = (length - 1) * stride + kernel_size - 2 * padding
        if dilation > 1:
            out_length = (length - 1) * stride + (kernel_size - 1) * dilation + 1
        out_length = (length - 1) * stride + kernel_size - 2 * padding

        # Initialize output
        output = torch.empty((batch_size, out_channels, out_length), dtype=x.dtype, device=x.device)

        # Launch kernel
        conv_transpose_1d_launcher(
            x, output, self.weight, bias,
            in_channels, out_channels, kernel_size, stride, padding, dilation,
            batch_size, length, out_length,
            x.dtype
        )

        return output