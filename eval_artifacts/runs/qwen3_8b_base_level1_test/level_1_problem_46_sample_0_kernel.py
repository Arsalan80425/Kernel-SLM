import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl

# Triton kernel for 3D Average Pooling
@triton.jit
def avg_pool_3d_kernel(
    input_ptr, output_ptr,
    kernel_size, stride, padding,
    batch, channels, depth, height, width,
    BLOCK_SIZE: tl.constexpr,
    num_warps: tl.constexpr,
    num_stages: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE
    # Compute the output index
    o_depth = offset // (width * height * channels)
    o_height = (offset % (width * height * channels)) // (width * channels)
    o_width = (offset % (width * channels)) // channels
    o_channel = offset % channels

    # Compute the input indices
    i_depth = o_depth * stride - padding
    i_height = o_height * stride - padding
    i_width = o_width * stride - padding

    # Initialize the sum and count
    sum_val = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    count = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)

    # Iterate over the kernel
    for k_depth in range(kernel_size):
        for k_height in range(kernel_size):
            for k_width in range(kernel_size):
                i_depth_k = i_depth + k_depth
                i_height_k = i_height + k_height
                i_width_k = i_width + k_width
                if (i_depth_k >= 0 and i_depth_k < depth and
                    i_height_k >= 0 and i_height_k < height and
                    i_width_k >= 0 and i_width_k < width):
                    i_idx = (i_depth_k * height * width + i_height_k * width + i_width_k) * channels + o_channel
                    val = tl.load(input_ptr + i_idx, mask=(i_depth_k < depth) & (i_height_k < height) & (i_width_k < width))
                    sum_val += val
                    count += 1

    # Compute the average
    avg = sum_val / count
    # Store the result
    o_idx = (o_depth * height * width + o_height * width + o_width) * channels + o_channel
    tl.store(output_ptr + o_idx, avg)

def get_grid_size(depth, height, width, kernel_size, stride, padding, BLOCK_SIZE):
    # Compute the output dimensions
    out_depth = (depth + 2 * padding - kernel_size) // stride + 1
    out_height = (height + 2 * padding - kernel_size) // stride + 1
    out_width = (width + 2 * padding - kernel_size) // stride + 1
    # Compute the number of output elements
    num_elements = out_depth * out_height * out_width * channels
    # Compute the grid size
    grid_size = (num_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
    return grid_size

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0):
        super(ModelNew, self).__init__()
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, depth, height, width = x.shape
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding

        # Compute output dimensions
        out_depth = (depth + 2 * padding - kernel_size) // stride + 1
        out_height = (height + 2 * padding - kernel_size) // stride + 1
        out_width = (width + 2 * padding - kernel_size) // stride + 1
        output_shape = (batch, channels, out_depth, out_height, out_width)

        # Allocate output tensor
        output = torch.empty(output_shape, dtype=x.dtype, device=x.device)

        # Launch Triton kernel
        BLOCK_SIZE = 128
        grid = (get_grid_size(depth, height, width, kernel_size, stride, padding, BLOCK_SIZE),)
        avg_pool_3d_kernel[grid](
            x.data_ptr(), output.data_ptr(),
            kernel_size, stride, padding,
            batch, channels, depth, height, width,
            BLOCK_SIZE,
            num_warps=4,
            num_stages=2
        )

        return output