import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for convolution
@triton.jit
def conv_kernel(
    in_ptr, out_ptr,
    in_channels, out_channels, kernel_size,
    height, width,
    stride, padding,
    scale_factor,
    BLOCK_SIZE: tl.constexpr,
    dtype: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(axis=0)
    off_h = tl.arange(0, BLOCK_SIZE)
    off_w = tl.arange(0, BLOCK_SIZE)
    h = pid * BLOCK_SIZE + off_h
    w = off_w

    # Compute the input indices
    h_start = h - padding
    w_start = w - padding
    h_end = h + padding
    w_end = w + padding

    # Initialize accumulator
    acc = tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=tl.float32)

    # Iterate over the input channels
    for c in range(in_channels):
        # Compute the input offset
        in_offset = (c * height * width) + (h_start * width + w_start)
        in_vals = tl.load(in_ptr + in_offset + tl.arange(0, BLOCK_SIZE) * width + tl.arange(0, BLOCK_SIZE), mask=(h_start < height) & (w_start < width), other=0.0)

        # Apply kernel
        kernel = tl.ones((BLOCK_SIZE, BLOCK_SIZE), dtype=tl.float32) / (kernel_size * kernel_size)
        in_vals = tl.dot(in_vals, kernel)

        # Accumulate
        acc += in_vals

    # Apply scale factor
    acc = acc * scale_factor

    # Apply min along channel dimension
    acc = tl.min(acc, axis=0)

    # Store the result
    out_offset = (pid * BLOCK_SIZE + off_h) * width + off_w
    tl.store(out_ptr + out_offset, acc)

# Triton kernel for min along channel dimension
@triton.jit
def min_kernel(
    in_ptr, out_ptr,
    in_channels, out_channels, height, width,
    BLOCK_SIZE: tl.constexpr,
    dtype: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(axis=0)
    off_h = tl.arange(0, BLOCK_SIZE)
    off_w = tl.arange(0, BLOCK_SIZE)
    h = pid * BLOCK_SIZE + off_h
    w = off_w

    # Initialize accumulator
    acc = tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=tl.float32)

    # Iterate over the input channels
    for c in range(in_channels):
        # Compute the input offset
        in_offset = (c * height * width) + (h * width + w)
        in_vals = tl.load(in_ptr + in_offset + tl.arange(0, BLOCK_SIZE) * width + tl.arange(0, BLOCK_SIZE), mask=(h < height) & (w < width), other=0.0)

        # Accumulate
        acc = tl.min(acc, in_vals)

    # Store the result
    out_offset = (pid * BLOCK_SIZE + off_h) * width + off_w
    tl.store(out_ptr + out_offset, acc)

# Custom CUDA C++ kernel for convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void conv_kernel(
    const half* in,
    half* out,
    int in_channels,
    int out_channels,
    int kernel_size,
    int height,
    int width,
    int stride,
    int padding,
    float scale_factor,
    int block_size
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int off_h = threadIdx.y;
    int off_w = threadIdx.z;
    int h = pid * block_size + off_h;
    int w = off_w;

    int h_start = h - padding;
    int w_start = w - padding;
    int h_end = h + padding;
    int w_end = w + padding;

    float acc = 0.0f;

    for (int c = 0; c < in_channels; c++) {
        int in_offset = c * height * width + h_start * width + w_start;
        float in_val = __half2float(in[in_offset + off_w]);
        acc += in_val;
    }

    acc *= scale_factor;
    out[pid * block_size + off_h * width + off_w] = __float2half(acc);
}
"""

# Custom CUDA C++ kernel for min along channel dimension
cpp_sources_min = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void min_kernel(
    const half* in,
    half* out,
    int in_channels,
    int height,
    int width,
    int block_size
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int off_h = threadIdx.y;
    int off_w = threadIdx.z;
    int h = pid * block_size + off_h;
    int w = off_w;

    float acc = 0.0f;

    for (int c = 0; c < in_channels; c++) {
        int in_offset = c * height * width + h * width + w;
        float in_val = __half2float(in[in_offset]);
        acc = fminf(acc, in_val);
    }

    out[pid * block_size + off_h * width + off_w] = __float2half(acc);
}
"""

# Load inline CUDA C++ kernels
conv_kernel_cuda = load_inline(
    name="conv_kernel",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["conv_kernel"],
    verbose=False
)

min_kernel_cuda = load_inline(
    name="min_kernel",
    cpp_sources=cpp_sources_min,
    cuda_sources="",
    functions=["min_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scale_factor):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.scale_factor = scale_factor

    def forward(self, x):
        # Convolution
        batch_size, in_channels, height, width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        scale_factor = self.scale_factor

        # Allocate output
        output = torch.empty((batch_size, out_channels, height, width), dtype=x.dtype, device=x.device)

        # Launch convolution kernel
        grid = (batch_size, 1)
        block = (1, 1, 1)
        conv_kernel_cuda(
            in=x,
            out=output,
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            height=height,
            width=width,
            stride=1,
            padding=kernel_size // 2,
            scale_factor=scale_factor,
            block_size=1,
            grid=grid,
            block=block
        )

        # Min along channel dimension
        output_min = torch.empty((batch_size, out_channels, height, width), dtype=x.dtype, device=x.device)
        grid = (batch_size, 1)
        block = (1, 1, 1)
        min_kernel_cuda(
            in=output,
            out=output_min,
            in_channels=out_channels,
            height=height,
            width=width,
            block_size=1,
            grid=grid,
            block=block
        )

        return output_min