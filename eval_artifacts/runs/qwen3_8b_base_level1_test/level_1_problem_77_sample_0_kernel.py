import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 3D transposed convolution
@triton.jit
def triton_conv_transpose3d_kernel(
    input_ptr, output_ptr, weight_ptr, bias_ptr,
    input_shape, output_shape, kernel_size, stride, padding, dilation,
    stride_d, stride_h, stride_w, out_channels, in_channels,
    BLOCK_SIZE: tl.constexpr, GROUP_SIZE: tl.constexpr
):
    # Compute the 3D index
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < output_shape[0] * output_shape[1] * output_shape[2] * output_shape[3] * output_shape[4]
    offset = tl.reshape(offset, (output_shape[0], output_shape[1], output_shape[2], output_shape[3], output_shape[4]))
    offset = tl.where(mask, offset, tl.zeros_like(offset))

    # Compute the input indices
    input_indices = tl.zeros((BLOCK_SIZE, 5), dtype=tl.int32)
    for d in range(3):
        input_indices[:, d] = tl.arange(0, BLOCK_SIZE)
    input_indices = tl.reshape(input_indices, (BLOCK_SIZE, 5))

    # Compute the output indices
    output_indices = tl.zeros((BLOCK_SIZE, 5), dtype=tl.int32)
    for d in range(3):
        output_indices[:, d] = tl.arange(0, BLOCK_SIZE)
    output_indices = tl.reshape(output_indices, (BLOCK_SIZE, 5))

    # Compute the weight indices
    weight_indices = tl.zeros((BLOCK_SIZE, 5), dtype=tl.int32)
    for d in range(3):
        weight_indices[:, d] = tl.arange(0, BLOCK_SIZE)
    weight_indices = tl.reshape(weight_indices, (BLOCK_SIZE, 5))

    # Compute the output
    output = tl.zeros((BLOCK_SIZE, out_channels), dtype=tl.float32)
    for d in range(3):
        for h in range(3):
            for w in range(3):
                input_d = output_indices[:, 0] + (d - kernel_size // 2) * stride_d
                input_h = output_indices[:, 1] + (h - kernel_size // 2) * stride_h
                input_w = output_indices[:, 2] + (w - kernel_size // 2) * stride_w
                input_d = tl.clamp(input_d, 0, input_shape[0] - 1)
                input_h = tl.clamp(input_h, 0, input_shape[1] - 1)
                input_w = tl.clamp(input_w, 0, input_shape[2] - 1)
                input_idx = input_d * input_shape[1] * input_shape[2] + input_h * input_shape[2] + input_w
                input_val = tl.load(input_ptr + input_idx, mask=mask)
                weight_idx = weight_indices[:, 0] * in_channels * kernel_size * kernel_size * kernel_size + weight_indices[:, 1] * kernel_size * kernel_size * kernel_size + weight_indices[:, 2] * kernel_size * kernel_size * kernel_size + weight_indices[:, 3] * kernel_size * kernel_size + weight_indices[:, 4] * kernel_size
                weight_val = tl.load(weight_ptr + weight_idx, mask=mask)
                output += input_val * weight_val

    # Apply bias
    if bias_ptr is not None:
        bias_val = tl.load(bias_ptr + output_indices[:, 0] * out_channels + output_indices[:, 1] * out_channels + output_indices[:, 2] * out_channels + output_indices[:, 3] * out_channels + output_indices[:, 4] * out_channels, mask=mask)
        output += bias_val

    # Store the output
    output_idx = output_indices[:, 0] * output_shape[1] * output_shape[2] * output_shape[3] * output_shape[4] + output_indices[:, 1] * output_shape[2] * output_shape[3] * output_shape[4] + output_indices[:, 2] * output_shape[3] * output_shape[4] + output_indices[:, 3] * output_shape[4] + output_indices[:, 4]
    tl.store(output_ptr + output_idx, output, mask=mask)

# Load the Triton kernel
triton_kernel = triton.jit(triton_conv_transpose3d_kernel)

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
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size, kernel_size))
        if bias:
            self.bias = nn.Parameter(torch.randn(out_channels))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, in_channels, depth, height, width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding
        dilation = self.dilation
        bias = self.bias

        # Compute output shape
        out_depth = (depth - 1) * stride + kernel_size - 2 * padding
        out_height = (height - 1) * stride + kernel_size - 2 * padding
        out_width = (width - 1) * stride + kernel_size - 2 * padding
        output_shape = (batch_size, out_channels, out_depth, out_height, out_width)

        # Allocate output
        output = torch.empty(output_shape, dtype=x.dtype, device=x.device)

        # Launch Triton kernel
        grid = (output_shape[0] * output_shape[1] * output_shape[2] * output_shape[3] * output_shape[4] + BLOCK_SIZE - 1) // BLOCK_SIZE
        triton_kernel(
            input_ptr=x.data_ptr(),
            output_ptr=output.data_ptr(),
            weight_ptr=self.weight.data_ptr(),
            bias_ptr=self.bias.data_ptr() if bias else None,
            input_shape=(depth, height, width),
            output_shape=output_shape,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            stride_d=stride,
            stride_h=stride,
            stride_w=stride,
            out_channels=out_channels,
            in_channels=in_channels,
            BLOCK_SIZE=128,
            GROUP_SIZE=1,
            num_warps=4,
            grid=grid
        )

        return output