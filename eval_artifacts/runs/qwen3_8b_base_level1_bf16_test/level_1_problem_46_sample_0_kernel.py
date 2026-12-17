import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 3D Average Pooling
@triton.jit
def avg_pool_kernel(
    input_ptr, output_ptr,
    kernel_size, stride, padding,
    batch, channels, depth, height, width,
    BLOCK_SIZE: tl.constexpr,
    num_warps: tl.constexpr = 8,
    num_stages: tl.constexpr = 3
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE
    # Compute the position in the input
    input_pos = offset + tl.arange(0, BLOCK_SIZE)
    # Compute the output position
    output_pos = input_pos // (kernel_size * kernel_size * kernel_size)
    # Compute the input position within the kernel
    input_pos_in_kernel = input_pos % (kernel_size * kernel_size * kernel_size)
    # Compute the input position in 3D
    input_pos_depth = input_pos_in_kernel // (kernel_size * kernel_size)
    input_pos_height = (input_pos_in_kernel % (kernel_size * kernel_size)) // kernel_size
    input_pos_width = input_pos_in_kernel % kernel_size
    # Compute the input position in the original tensor
    input_pos = output_pos * (kernel_size * kernel_size * kernel_size) + input_pos_in_kernel
    # Load input values
    input_vals = tl.load(input_ptr + input_pos, mask=input_pos < (batch * channels * depth * height * width), other=0.0)
    # Compute average
    avg = tl.sum(input_vals) / (kernel_size * kernel_size * kernel_size)
    # Store output
    tl.store(output_ptr + output_pos, avg)

# Custom model using Triton kernel
class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0):
        super(ModelNew, self).__init__()
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, depth, height, width = x.shape
        out_depth = (depth + 2 * self.padding - self.kernel_size) // self.stride + 1
        out_height = (height + 2 * self.padding - self.kernel_size) // self.stride + 1
        out_width = (width + 2 * self.padding - self.kernel_size) // self.stride + 1
        output_shape = (batch, channels, out_depth, out_height, out_width)
        
        # Allocate output tensor
        output = torch.empty(output_shape, dtype=x.dtype, device=x.device)
        
        # Launch Triton kernel
        num_elements = output.numel()
        num_blocks = (num_elements + 128 - 1) // 128
        avg_pool_kernel[(num_blocks,)](
            x.data_ptr(), output.data_ptr(),
            self.kernel_size, self.stride, self.padding,
            batch, channels, depth, height, width,
            128
        )
        
        return output