import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for ConvTranspose2d with Mish, Hardtanh, and scaling
# This kernel is a simplified version for demonstration and may need further optimization
# for production use.

# Define the Triton kernel
@triton.jit
def conv_transpose_mish_hardtanh_scale_kernel(
    in_ptr, out_ptr, weight_ptr, bias_ptr, add_value, scale,
    in_channels, out_channels, kernel_size, stride, padding, output_padding,
    height, width, batch_size, num_blocks, BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    block_id = pid // (num_blocks // 2)
    block_idx = pid % (num_blocks // 2)

    # Compute the output position
    out_h = block_id * BLOCK_SIZE
    out_w = block_idx * BLOCK_SIZE

    # Compute the input position
    in_h = out_h * stride - padding
    in_w = out_w * stride - padding

    # Compute the range of input positions
    in_h_start = in_h
    in_h_end = in_h + kernel_size
    in_w_start = in_w
    in_w_end = in_w + kernel_size

    # Initialize the output
    out_val = tl.zeros([BLOCK_SIZE, BLOCK_SIZE], dtype=tl.float32)

    # Iterate over the input positions
    for i in range(BLOCK_SIZE):
        for j in range(BLOCK_SIZE):
            # Compute the input position
            in_h = out_h + i
            in_w = out_w + j

            # Compute the input index
            in_idx = (in_h * width + in_w) * in_channels
            in_val = tl.load(in_ptr + in_idx, mask=in_h >= 0 and in_h < height and in_w >= 0 and in_w < width)

            # Compute the weight index
            weight_idx = (i * width + j) * in_channels
            weight_val = tl.load(weight_ptr + weight_idx, mask=i < kernel_size and j < kernel_size)

            # Compute the dot product
            out_val[i, j] += in_val * weight_val

    # Apply bias
    bias_val = tl.load(bias_ptr + out_h * out_channels + out_w)
    out_val += bias_val

    # Apply Mish activation
    out_val = out_val * tl.exp(-0.5 * out_val) + 0.5 * out_val

    # Apply add_value
    out_val += add_value

    # Apply Hardtanh activation
    out_val = tl.where(out_val > 1.0, 1.0, out_val)
    out_val = tl.where(out_val < -1.0, -1.0, out_val)

    # Apply scale
    out_val *= scale

    # Store the result
    out_idx = (out_h * width + out_w) * out_channels
    tl.store(out_ptr + out_idx, out_val)

# Define the ModelNew class
class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, add_value, scale):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.add_value = add_value
        self.scale = scale

        # Compute the output size
        self.output_height = (height - 1) * stride + kernel_size - 2 * padding + output_padding
        self.output_width = (width - 1) * stride + kernel_size - 2 * padding + output_padding

        # Initialize weights and bias
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.randn(out_channels))

    def forward(self, x):
        # Ensure input is in BF16
        x = x.to(torch.bfloat16)

        # Allocate output
        output = torch.empty_like(x)

        # Compute the number of blocks
        num_blocks = (self.output_height * self.output_width + 1) // 2

        # Launch the kernel
        grid = (num_blocks,)
        conv_transpose_mish_hardtanh_scale_kernel[grid](
            x.data_ptr(), output.data_ptr(), self.weight.data_ptr(), self.bias.data_ptr(),
            self.add_value, self.scale,
            self.in_channels, self.out_channels, self.kernel_size, self.stride, self.padding, self.output_padding,
            self.output_height, self.output_width, x.size(0), num_blocks, 2
        )

        return output.to(x.dtype)