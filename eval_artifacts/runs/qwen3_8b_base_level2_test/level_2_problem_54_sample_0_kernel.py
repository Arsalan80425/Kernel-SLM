import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for convolution
@triton.jit
def conv_kernel(
    in_ptr, out_ptr, weight_ptr, bias_ptr,
    in_channels, out_channels, kernel_size,
    height, width, batch_size,
    stride, padding, dilation,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position within the block
    pid = tl.program_id(axis=0)
    block_id = pid // (height * width)
    block_h = (pid // width) % height
    block_w = pid % width

    # Compute the offset in the output
    out_h = block_h
    out_w = block_w
    out_idx = out_h * width + out_w
    out_offset = out_idx * out_channels
    out_base = out_offset + out_ptr

    # Compute the input offset
    in_offset = (out_h * stride - padding) * width + (out_w * stride - padding)
    in_base = in_offset * in_channels + in_ptr

    # Initialize the accumulator
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    # Iterate over the block
    for k in range(BLOCK_SIZE):
        # Load input
        in_val = tl.load(in_base + k, mask=k < in_channels, other=0.0)
        # Load weight
        weight_val = tl.load(weight_ptr + k, other=0.0)
        # Multiply and accumulate
        acc += in_val * weight_val

    # Store the result
    tl.store(out_base, acc)

# Triton kernel for GELU
@triton.jit
def gelu_kernel(
    in_ptr, out_ptr,
    height, width, batch_size,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    block_id = pid // (height * width)
    block_h = (pid // width) % height
    block_w = pid % width

    in_offset = block_h * width + block_w
    in_base = in_offset * batch_size + in_ptr
    out_offset = in_offset * batch_size + out_ptr

    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    for k in range(BLOCK_SIZE):
        val = tl.load(in_base + k, mask=k < batch_size, other=0.0)
        # GELU approximation: 0.5 * x * (1 + erf(x / sqrt(2)))
        x = val
        erf_val = tl.erf(x / tl.sqrt(tl.float32(2)))
        acc += 0.5 * x * (1 + erf_val)

    tl.store(out_base, acc)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, multiplier_shape):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.multiplier_shape = multiplier_shape
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape))
        self.bias = nn.Parameter(torch.zeros(out_channels, 1, 1))
        self.register_buffer('weight', torch.randn(out_channels, in_channels, kernel_size, kernel_size))
        self.register_buffer('bias', torch.zeros(out_channels, 1, 1))
        self.stride = 1
        self.padding = (kernel_size - 1) // 2
        self.dilation = 1

    def forward(self, x):
        # Custom convolution
        batch_size, in_channels, height, width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding
        dilation = self.dilation

        # Compute output shape
        out_h = (height + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
        out_w = (width + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1

        # Allocate output
        out = torch.empty(batch_size, out_channels, out_h, out_w, device=x.device, dtype=x.dtype)

        # Launch convolution kernel
        num_blocks = (height * width) * out_channels
        grid = (num_blocks, )
        conv_kernel[grid](
            x.data_ptr(), out.data_ptr(), self.weight.data_ptr(), self.bias.data_ptr(),
            in_channels, out_channels, kernel_size,
            height, width, batch_size,
            stride, padding, dilation,
            BLOCK_SIZE=16
        )

        # Multiply by multiplier
        out = out * self.multiplier

        # Apply GELU
        gelu_kernel[grid](
            out.data_ptr(), out.data_ptr(),
            out_h, out_w, batch_size,
            BLOCK_SIZE=16
        )

        return out