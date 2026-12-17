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
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position within the block
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    block_mask = tl.arange(0, BLOCK_SIZE) < height

    # Compute the offset for the current block
    offset = tl.arange(0, BLOCK_SIZE)
    offset = offset + block_start

    # Compute the index in the output
    out_idx = offset
    out_idx = out_idx * out_channels + tl.arange(0, out_channels)
    out_idx = out_idx + tl.arange(0, out_channels) * height * width

    # Compute the index in the input
    in_idx = offset
    in_idx = in_idx * in_channels + tl.arange(0, in_channels)
    in_idx = in_idx + tl.arange(0, in_channels) * height * width

    # Load input values
    in_vals = tl.load(in_ptr + in_idx, mask=block_mask, other=0.0)

    # Compute the convolution
    out_vals = tl.sum(in_vals * tl.arange(0, kernel_size), axis=1)

    # Store output values
    tl.store(out_ptr + out_idx, out_vals)

# Triton kernel for average pooling
@triton.jit
def avg_pool_kernel(
    in_ptr, out_ptr,
    in_channels, out_channels, kernel_size,
    height, width,
    pool_kernel_size,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position within the block
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    block_mask = tl.arange(0, BLOCK_SIZE) < height

    # Compute the offset for the current block
    offset = tl.arange(0, BLOCK_SIZE)
    offset = offset + block_start

    # Compute the index in the output
    out_idx = offset
    out_idx = out_idx * out_channels + tl.arange(0, out_channels)
    out_idx = out_idx + tl.arange(0, out_channels) * height * width

    # Compute the index in the input
    in_idx = offset
    in_idx = in_idx * in_channels + tl.arange(0, in_channels)
    in_idx = in_idx + tl.arange(0, in_channels) * height * width

    # Load input values
    in_vals = tl.load(in_ptr + in_idx, mask=block_mask, other=0.0)

    # Compute the average pooling
    out_vals = tl.sum(in_vals) / pool_kernel_size

    # Store output values
    tl.store(out_ptr + out_idx, out_vals)

# Triton kernel for sigmoid
@triton.jit
def sigmoid_kernel(
    in_ptr, out_ptr,
    height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position within the block
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    block_mask = tl.arange(0, BLOCK_SIZE) < height

    # Compute the offset for the current block
    offset = tl.arange(0, BLOCK_SIZE)
    offset = offset + block_start

    # Compute the index in the output
    out_idx = offset
    out_idx = out_idx * width + tl.arange(0, width)

    # Load input values
    in_vals = tl.load(in_ptr + out_idx, mask=block_mask, other=0.0)

    # Compute the sigmoid
    out_vals = 1.0 / (1.0 + tl.exp(-in_vals))

    # Store output values
    tl.store(out_ptr + out_idx, out_vals)

# Triton kernel for sum over spatial dimensions
@triton.jit
def sum_kernel(
    in_ptr, out_ptr,
    height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position within the block
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    block_mask = tl.arange(0, BLOCK_SIZE) < height

    # Compute the offset for the current block
    offset = tl.arange(0, BLOCK_SIZE)
    offset = offset + block_start

    # Compute the index in the output
    out_idx = offset
    out_idx = out_idx * width + tl.arange(0, width)

    # Load input values
    in_vals = tl.load(in_ptr + out_idx, mask=block_mask, other=0.0)

    # Compute the sum
    out_vals = tl.sum(in_vals)

    # Store output values
    tl.store(out_ptr + out_idx, out_vals)

# Custom CUDA C++ kernel for convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <stdio.h>

__global__ void conv_kernel(
    const float* in,
    float* out,
    int in_channels,
    int out_channels,
    int kernel_size,
    int height,
    int width,
    int stride,
    int padding
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= height * width * out_channels) return;

    int out_idx = idx;
    int in_idx = idx * in_channels;
    float val = 0.0f;

    for (int c = 0; c < in_channels; c++) {
        val += in[in_idx + c];
    }

    out[out_idx] = val;
}
"""

# Custom CUDA C++ kernel for average pooling
cpp_sources += """
__global__ void avg_pool_kernel(
    const float* in,
    float* out,
    int in_channels,
    int out_channels,
    int kernel_size,
    int height,
    int width,
    int pool_kernel_size
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= height * width * out_channels) return;

    int out_idx = idx;
    int in_idx = idx * in_channels;
    float val = 0.0f;

    for (int c = 0; c < in_channels; c++) {
        val += in[in_idx + c];
    }

    out[out_idx] = val / pool_kernel_size;
}
"""

# Custom CUDA C++ kernel for sigmoid
cpp_sources += """
__global__ void sigmoid_kernel(
    const float* in,
    float* out,
    int height,
    int width
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= height * width) return;

    float val = in[idx];
    float out_val = 1.0f / (1.0f + expf(-val));
    out[idx] = out_val;
}
"""

# Custom CUDA C++ kernel for sum over spatial dimensions
cpp_sources += """
__global__ void sum_kernel(
    const float* in,
    float* out,
    int height,
    int width
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= height * width) return;

    float val = in[idx];
    out[idx] = val;
}
"""

# Load the CUDA C++ kernels
custom_ops = load_inline(
    name="custom_ops",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=[
        "conv_kernel",
        "avg_pool_kernel",
        "sigmoid_kernel",
        "sum_kernel"
    ],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, pool_kernel_size):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.pool_kernel_size = pool_kernel_size

    def forward(self, x):
        # Convolution
        batch_size, in_channels, height, width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = 1
        padding = 0

        # Allocate output
        out_conv = torch.empty((batch_size, out_channels, height, width), device=x.device, dtype=x.dtype)

        # Launch convolution kernel
        grid = (height * width, )
        custom_ops.conv_kernel(
            in=x,
            out=out_conv,
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            height=height,
            width=width,
            stride=stride,
            padding=padding,
            grid=grid,
            block=(128, 1, 1)
        )

        # Average pooling
        out_pool = torch.empty((batch_size, out_channels, height, width), device=x.device, dtype=x.dtype)

        # Launch average pooling kernel
        grid = (height * width, )
        custom_ops.avg_pool_kernel(
            in=out_conv,
            out=out_pool,
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            height=height,
            width=width,
            pool_kernel_size=self.pool_kernel_size,
            grid=grid,
            block=(128, 1, 1)
        )

        # Sigmoid
        out_sigmoid = torch.empty((batch_size, out_channels, height, width), device=x.device, dtype=x.dtype)

        # Launch sigmoid kernel
        grid = (height * width, )
        custom_ops.sigmoid_kernel(
            in=out_pool,
            out=out_sigmoid,
            height=height,
            width=width,
            grid=grid,
            block=(128, 1, 1)
        )

        # Sum over spatial dimensions
        out_sum = torch.empty((batch_size, out_channels), device=x.device, dtype=x.dtype)

        # Launch sum kernel
        grid = (out_channels, )
        custom_ops.sum_kernel(
            in=out_sigmoid,
            out=out_sum,
            height=height,
            width=width,
            grid=grid,
            block=(128, 1, 1)
        )

        return out_sum