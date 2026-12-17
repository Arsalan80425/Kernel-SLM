import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 1D Average Pooling
@triton.jit
def avg_pool_kernel(
    x_ptr,  # pointer to input tensor
    out_ptr,  # pointer to output tensor
    kernel_size: tl.int32,
    stride: tl.int32,
    padding: tl.int32,
    batch: tl.int32,
    in_channels: tl.int32,
    input_length: tl.int32,
    output_length: tl.int32,
    BLOCK_SIZE: tl.constexpr,
):
    # Compute the index in the output tensor
    pid = tl.program_id(0)
    num_blocks = tl.num_programs(0)
    if pid >= num_blocks:
        return

    # Compute the index in the input tensor
    out_idx = pid
    in_idx = out_idx * stride - padding
    in_idx = tl.max(tl.min(in_idx, input_length - 1), 0)

    # Compute the start and end indices in the input for this output position
    start = in_idx
    end = tl.min(in_idx + kernel_size, input_length)
    range_size = end - start

    # Compute the sum of the input values in the window
    sum_val = tl.zeros((1,), dtype=tl.float32)
    for i in range(range_size):
        x = tl.load(x_ptr + (out_idx * in_channels + i) * input_length + start + i)
        sum_val += x

    # Compute the average and store it in the output
    avg = sum_val / tl.float32(range_size)
    tl.store(out_ptr + (out_idx * in_channels) + pid, avg)

# Triton kernel launcher
def avg_pool_launcher(x, kernel_size, stride, padding):
    batch, in_channels, input_length = x.shape
    output_length = (input_length + 2 * padding - kernel_size) // stride + 1
    out = torch.empty((batch, in_channels, output_length), device=x.device, dtype=x.dtype)

    # Determine the block size
    BLOCK_SIZE = 128

    # Launch the kernel
    grid = (output_length,)
    avg_pool_kernel[grid, (BLOCK_SIZE,)](
        x,
        out,
        kernel_size,
        stride,
        padding,
        batch,
        in_channels,
        input_length,
        output_length,
        BLOCK_SIZE
    )

    return out

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = 1, padding: int = 0):
        super(ModelNew, self).__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure the input is on the correct device and dtype
        x = x.to(device=x.device, dtype=torch.float32)
        output_length = (x.shape[2] + 2 * self.padding - self.kernel_size) // self.stride + 1
        out = torch.empty((x.shape[0], x.shape[1], output_length), device=x.device, dtype=x.dtype)
        avg_pool_launcher(x, self.kernel_size, self.stride, self.padding)
        return out.to(dtype=x.dtype)