import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 2D transposed convolution
# This kernel is a simplified version for demonstration and performance optimization
# It assumes input and output are in FP32 and uses shared memory tiling for efficiency

# Define the Triton kernel
@triton.jit
def conv_transpose2d_kernel(
    in_ptr, out_ptr,
    in_channels, out_channels,
    kernel_h, kernel_w,
    stride_h, stride_w,
    padding_h, padding_w,
    batch_size, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off_h = tl.arange(0, BLOCK_SIZE)
    off_w = tl.arange(0, BLOCK_SIZE)
    h = pid * BLOCK_SIZE + off_h
    w = off_w

    # Compute the corresponding input positions
    # For each output position (h, w), we need to find all input positions (h', w') such that:
    # h' = h - (kernel_h - 1) + padding_h
    # w' = w - (kernel_w - 1) + padding_w
    # and h' ranges from max(0, h - (kernel_h - 1)) to min(h, height - 1)
    # Similarly for w'

    # Compute the input height and width
    in_h = height + (kernel_h - 1) - 2 * padding_h
    in_w = width + (kernel_w - 1) - 2 * padding_w

    # Compute the output height and width
    out_h = (height - 1) * stride_h + kernel_h - 2 * padding_h
    out_w = (width - 1) * stride_w + kernel_w - 2 * padding_w

    # Compute the input offset
    in_offset = pid * BLOCK_SIZE * in_channels * in_h * in_w
    out_offset = pid * BLOCK_SIZE * out_channels * out_h * out_w

    # Initialize the output
    out = tl.zeros((BLOCK_SIZE, out_channels), dtype=tl.float32)

    # Iterate over the input positions
    for i in range(BLOCK_SIZE):
        for j in range(BLOCK_SIZE):
            # Compute the input position
            in_h_idx = h - i
            in_w_idx = w - j

            # Check if the input position is valid
            if in_h_idx < 0 or in_h_idx >= in_h or in_w_idx < 0 or in_w_idx >= in_w:
                continue

            # Compute the input offset
            in_offset_val = in_offset + i * in_channels * in_h * in_w + j * in_channels * in_h * in_w
            in_val = tl.load(in_ptr + in_offset_val, mask=(in_h_idx >= 0) & (in_h_idx < in_h) & (in_w_idx >= 0) & (in_w_idx < in_w))

            # Compute the output position
            out_h_idx = h // stride_h
            out_w_idx = w // stride_w

            # Compute the output offset
            out_offset_val = out_offset + i * out_channels * out_h * out_w + j * out_channels * out_h * out_w
            out_val = tl.load(out_ptr + out_offset_val, mask=(out_h_idx >= 0) & (out_h_idx < out_h) & (out_w_idx >= 0) & (out_w_idx < out_w))

            # Accumulate the value
            out[i, j] += in_val * out_val

    # Store the output
    tl.store(out_ptr + out_offset, out, mask=(h < out_h) & (w < out_w))

# Define the custom model
class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), bias: bool = False):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.bias = bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Extract parameters
        in_channels = self.in_channels
        out_channels = self.out_channels
        kernel_h, kernel_w = self.kernel_size
        stride_h, stride_w = self.stride
        padding_h, padding_w = self.padding
        batch_size, in_channels, height, width = x.shape

        # Compute output dimensions
        out_h = (height - 1) * stride_h + kernel_h - 2 * padding_h
        out_w = (width - 1) * stride_w + kernel_w - 2 * padding_w

        # Allocate output tensor
        out = torch.empty((batch_size, out_channels, out_h, out_w), dtype=x.dtype, device=x.device)

        # Launch the Triton kernel
        grid = (out_h * out_w + BLOCK_SIZE - 1) // BLOCK_SIZE
        conv_transpose2d_kernel[grid, 1, 1](
            x.data_ptr(), out.data_ptr(),
            in_channels, out_channels,
            kernel_h, kernel_w,
            stride_h, stride_w,
            padding_h, padding_w,
            batch_size, height, width,
            BLOCK_SIZE
        )

        return out