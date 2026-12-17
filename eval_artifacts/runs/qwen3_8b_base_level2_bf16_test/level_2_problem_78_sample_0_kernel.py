import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 3D transposed convolution
@triton.jit
def conv_transpose3d_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, kernel_size, stride, padding,
    batch_size, depth, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the 3D index
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE
    # Compute the 3D position
    d = offset // (height * width)
    h = (offset // width) % height
    w = offset % width
    # Compute the output position
    out_d = d
    out_h = h
    out_w = w
    # Compute the input positions
    in_d_start = max(0, out_d - padding)
    in_d_end = min(depth, out_d + kernel_size - padding)
    in_h_start = max(0, out_h - padding)
    in_h_end = min(height, out_h + kernel_size - padding)
    in_w_start = max(0, out_w - padding)
    in_w_end = min(width, out_w + kernel_size - padding)
    # Initialize output
    out_val = 0.0
    # Iterate over input positions
    for in_d in range(in_d_start, in_d_end):
        for in_h in range(in_h_start, in_h_end):
            for in_w in range(in_w_start, in_w_end):
                in_idx = (in_d * height * width + in_h * width + in_w) * in_channels
                in_val = tl.load(input_ptr + in_idx)
                out_val += in_val
    # Store output
    out_idx = (out_d * height * width + out_h * width + out_w) * out_channels
    tl.store(output_ptr + out_idx, out_val)

# Triton kernel for max pooling
@triton.jit
def max_pool3d_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, kernel_size, stride,
    batch_size, depth, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the 3D index
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE
    # Compute the 3D position
    d = offset // (height * width)
    h = (offset // width) % height
    w = offset % width
    # Compute the output position
    out_d = d // stride
    out_h = h // stride
    out_w = w // stride
    # Compute the input positions
    in_d_start = d
    in_d_end = d + kernel_size
    in_h_start = h
    in_h_end = h + kernel_size
    in_w_start = w
    in_w_end = w + kernel_size
    # Initialize output
    out_val = -float('inf')
    # Iterate over input positions
    for in_d in range(in_d_start, in_d_end):
        for in_h in range(in_h_start, in_h_end):
            for in_w in range(in_w_start, in_w_end):
                in_idx = (in_d * height * width + in_h * width + in_w) * in_channels
                in_val = tl.load(input_ptr + in_idx)
                if in_val > out_val:
                    out_val = in_val
    # Store output
    out_idx = (out_d * height * width + out_h * width + out_w) * out_channels
    tl.store(output_ptr + out_idx, out_val)

# Triton kernel for sum over channel dimension
@triton.jit
def sum_channels_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, batch_size, depth, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the 3D index
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE
    # Compute the 3D position
    d = offset // (height * width)
    h = (offset // width) % height
    w = offset % width
    # Compute the output position
    out_d = d
    out_h = h
    out_w = w
    # Initialize output
    out_val = 0.0
    # Iterate over input channels
    for c in range(in_channels):
        in_idx = (d * height * width + h * width + w) * in_channels + c
        in_val = tl.load(input_ptr + in_idx)
        out_val += in_val
    # Store output
    out_idx = (out_d * height * width + out_h * width + out_w) * out_channels
    tl.store(output_ptr + out_idx, out_val)

# Custom CUDA C++ extension for the model
class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x):
        # Convert input to BF16
        x = x.to(torch.bfloat16)
        # Allocate output for conv transpose
        batch_size, in_channels, depth, height, width = x.shape
        out_depth = (depth - 1) * self.stride + self.kernel_size
        out_height = (height - 1) * self.stride + self.kernel_size
        out_width = (width - 1) * self.stride + self.kernel_size
        conv_out = torch.empty((batch_size, self.out_channels, out_depth, out_height, out_width), dtype=torch.bfloat16, device=x.device)
        # Launch conv transpose kernel
        grid = (out_depth * out_height * out_width,)
        conv_transpose3d_kernel[grid](x.data_ptr(), conv_out.data_ptr(),
                                      self.in_channels, self.out_channels, self.kernel_size, self.stride, self.padding,
                                      batch_size, depth, height, width,
                                      BLOCK_SIZE=16)
        # Allocate output for max pool 1
        max_pool1_out = torch.empty((batch_size, self.out_channels, out_depth // 2, out_height // 2, out_width // 2), dtype=torch.bfloat16, device=x.device)
        # Launch max pool 1 kernel
        grid = (out_depth // 2 * out_height // 2 * out_width // 2,)
        max_pool3d_kernel[grid](conv_out.data_ptr(), max_pool1_out.data_ptr(),
                                self.out_channels, self.out_channels, 2, self.stride,
                                batch_size, out_depth, out_height, out_width,
                                BLOCK_SIZE=16)
        # Allocate output for max pool 2
        max_pool2_out = torch.empty((batch_size, self.out_channels, (out_depth // 2) // 3, (out_height // 2) // 3, (out_width // 2) // 3), dtype=torch.bfloat16, device=x.device)
        # Launch max pool 2 kernel
        grid = ((out_depth // 2) // 3 * (out_height // 2) // 3 * (out_width // 2) // 3,)
        max_pool3d_kernel[grid](max_pool1_out.data_ptr(), max_pool2_out.data_ptr(),
                                self.out_channels, self.out_channels, 3, self.stride,
                                batch_size, out_depth // 2, out_height // 2, out_width // 2,
                                BLOCK_SIZE=16)
        # Allocate output for sum over channels
        sum_out = torch.empty((batch_size, 1, (out_depth // 2) // 3, (out_height // 2) // 3, (out_width // 2) // 3), dtype=torch.bfloat16, device=x.device)
        # Launch sum channels kernel
        grid = ((out_depth // 2) // 3 * (out_height // 2) // 3 * (out_width // 2) // 3,)
        sum_channels_kernel[grid](max_pool2_out.data_ptr(), sum_out.data_ptr(),
                                  self.out_channels, 1, batch_size, out_depth // 2, out_height // 2, out_width // 2,
                                  BLOCK_SIZE=16)
        # Convert output back to original dtype
        return sum_out.to(x.dtype)