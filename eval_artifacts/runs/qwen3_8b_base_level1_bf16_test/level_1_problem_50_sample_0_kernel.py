import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for Conv2d
@triton.jit
def conv2d_kernel(
    input_ptr, weight_ptr, output_ptr,
    input_channels, output_channels, kernel_size,
    stride, padding, batch_size, input_height, input_width,
    output_height, output_width,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    INPUT_TYPE: tl.constexpr,
    OUTPUT_TYPE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offset = tl.reshape(offset, (BLOCK_SIZE,))

    # Compute the position in the input
    input_pos = offset // (input_channels * input_width * input_height)
    input_channel = (input_pos // (input_width * input_height)) % input_channels
    input_flat = (input_pos // input_width) % input_height
    input_width_pos = input_pos % input_width

    # Compute the position in the output
    output_flat = offset // (output_channels * output_width * output_height)
    output_channel = (output_flat // (output_width * output_height)) % output_channels
    output_flat = (output_flat // output_width) % output_height
    output_width_pos = output_flat % output_width

    # Compute the input indices for this output position
    input_h = output_flat - padding
    input_w = output_width_pos - padding
    input_h = tl.clamp(input_h, 0, input_height - 1)
    input_w = tl.clamp(input_w, 0, input_width - 1)

    # Load weights
    weight_idx = (output_channel * input_channels + input_channel) * kernel_size * kernel_size
    weight = tl.load(weight_ptr + weight_idx, input_type=INPUT_TYPE)

    # Compute the sum
    sum_val = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for i in range(kernel_size):
        for j in range(kernel_size):
            input_idx = (input_h + i) * input_width + input_w + j
            input_val = tl.load(input_ptr + input_idx, input_type=INPUT_TYPE)
            sum_val += input_val * weight

    # Cast to output type
    sum_val = tl.cast(sum_val, OUTPUT_TYPE)
    tl.store(output_ptr + offset, sum_val)

# Custom Conv2d layer using Triton
class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        super(ModelNew, self).__init__()
        self.in_channels = 3
        self.out_channels = 96
        self.kernel_size = 11
        self.stride = 4
        self.padding = 2
        self.weight = torch.nn.Parameter(torch.randn(self.out_channels, self.in_channels, self.kernel_size, self.kernel_size, dtype=torch.bfloat16))
        self.bias = torch.nn.Parameter(torch.randn(self.out_channels, dtype=torch.bfloat16))

    def forward(self, x):
        batch_size, in_channels, in_height, in_width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding

        # Compute output dimensions
        out_height = (in_height + 2 * padding - kernel_size) // stride + 1
        out_width = (in_width + 2 * padding - kernel_size) // stride + 1

        # Allocate output
        output = torch.empty((batch_size, out_channels, out_height, out_width), dtype=x.dtype, device=x.device)

        # Launch Triton kernel
        grid = (out_channels * out_height * out_width + BLOCK_SIZE - 1) // BLOCK_SIZE
        conv2d_kernel[grid,](
            x.data_ptr(), self.weight.data_ptr(), output.data_ptr(),
            in_channels, out_channels, kernel_size,
            stride, padding, batch_size, in_height, in_width,
            out_height, out_width,
            BLOCK_SIZE=128,
            GROUP_SIZE=1,
            INPUT_TYPE=tl.bfloat16,
            OUTPUT_TYPE=tl.bfloat16
        )

        return output