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
    block_mask = tl.where(block_end > height, height - block_start, BLOCK_SIZE)

    # Compute the offset for the current block
    offset = tl.arange(0, BLOCK_SIZE)
    offsets = (offset + block_start) * width + tl.arange(0, out_channels) * in_channels * width + tl.arange(0, in_channels) * width

    # Load input data
    in_data = tl.load(in_ptr + offsets, mask=offsets < height * width * in_channels, other=0.0)
    in_data = in_data.reshape((BLOCK_SIZE, out_channels, in_channels))

    # Perform convolution
    out_data = tl.zeros((BLOCK_SIZE, out_channels), dtype=tl.float32)
    for k in range(kernel_size):
        for i in range(out_channels):
            for j in range(in_channels):
                out_data += in_data[:, i, j] * tl.ones((BLOCK_SIZE, 1), dtype=tl.float32)

    # Store output
    tl.store(out_ptr + offsets, out_data, mask=offsets < height * width * out_channels)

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
    block_mask = tl.where(block_end > height, height - block_start, BLOCK_SIZE)

    # Compute the offset for the current block
    offset = tl.arange(0, BLOCK_SIZE)
    offsets = (offset + block_start) * width + tl.arange(0, out_channels) * in_channels * width + tl.arange(0, in_channels) * width

    # Load input data
    in_data = tl.load(in_ptr + offsets, mask=offsets < height * width * in_channels, other=0.0)
    in_data = in_data.reshape((BLOCK_SIZE, out_channels, in_channels))

    # Perform average pooling
    out_data = tl.zeros((BLOCK_SIZE, out_channels), dtype=tl.float32)
    for k in range(pool_kernel_size):
        for i in range(out_channels):
            for j in range(in_channels):
                out_data += in_data[:, i, j] * tl.ones((BLOCK_SIZE, 1), dtype=tl.float32)

    # Compute average
    out_data /= pool_kernel_size

    # Store output
    tl.store(out_ptr + offsets, out_data, mask=offsets < height * width * out_channels)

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
    block_mask = tl.where(block_end > height, height - block_start, BLOCK_SIZE)

    # Compute the offset for the current block
    offset = tl.arange(0, BLOCK_SIZE)
    offsets = (offset + block_start) * width + tl.arange(0, width)

    # Load input data
    in_data = tl.load(in_ptr + offsets, mask=offsets < height * width, other=0.0)

    # Compute sigmoid
    out_data = 1.0 / (1.0 + tl.exp(-in_data))

    # Store output
    tl.store(out_ptr + offsets, out_data, mask=offsets < height * width)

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
    block_mask = tl.where(block_end > height, height - block_start, BLOCK_SIZE)

    # Compute the offset for the current block
    offset = tl.arange(0, BLOCK_SIZE)
    offsets = (offset + block_start) * width + tl.arange(0, width)

    # Load input data
    in_data = tl.load(in_ptr + offsets, mask=offsets < height * width, other=0.0)

    # Compute sum
    out_data = tl.sum(in_data, axis=0)

    # Store output
    tl.store(out_ptr + offset, out_data, mask=offset < height)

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
    int padding
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int out_idx = idx / width;
    int in_idx = idx % width;
    int out_channel = out_idx / (height * width);
    int in_channel = (out_idx % (height * width)) / width;
    int in_offset = in_idx + padding;
    int out_offset = out_idx;

    float sum = 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
        sum += in[in_offset + k * width * in_channels + in_channel];
    }
    out[out_offset] = __half2half(sum);
}
"""

# Custom CUDA C++ kernel for average pooling
cpp_sources += """
__global__ void avg_pool_kernel(
    const half* in,
    half* out,
    int in_channels,
    int out_channels,
    int kernel_size,
    int height,
    int width,
    int pool_kernel_size
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int out_idx = idx / width;
    int in_idx = idx % width;
    int out_channel = out_idx / (height * width);
    int in_channel = (out_idx % (height * width)) / width;
    int in_offset = in_idx;
    int out_offset = out_idx;

    float sum = 0.0f;
    for (int k = 0; k < pool_kernel_size; ++k) {
        sum += in[in_offset + k * width * in_channels + in_channel];
    }
    out[out_offset] = __half2half(sum / pool_kernel_size);
}
"""

# Custom CUDA C++ kernel for sigmoid
cpp_sources += """
__global__ void sigmoid_kernel(
    const half* in,
    half* out,
    int height,
    int width
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int out_idx = idx;
    int in_idx = idx;

    float val = __half2float(in[in_idx]);
    float sigmoid = 1.0f / (1.0f + expf(-val));
    out[out_idx] = __half2half(sigmoid);
}
"""

# Custom CUDA C++ kernel for sum over spatial dimensions
cpp_sources += """
__global__ void sum_kernel(
    const half* in,
    half* out,
    int height,
    int width
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int out_idx = idx;
    int in_idx = idx;

    float val = __half2float(in[in_idx]);
    out[out_idx] = __half2half(val);
}
"""

# Load the CUDA C++ kernels
custom_ops = load_inline(
    name="custom_ops",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["conv_kernel", "avg_pool_kernel", "sigmoid_kernel", "sum_kernel"],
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
        in_channels = self.in_channels
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        height, width = x.shape[2], x.shape[3]
        stride = 1
        padding = 1

        # Allocate output
        out = torch.empty_like(x)

        # Launch convolution kernel
        grid = (height * width + 255) // 256
        custom_ops.conv_kernel(
            in=x.contiguous().view(-1),
            out=out.contiguous().view(-1),
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            height=height,
            width=width,
            stride=stride,
            padding=padding,
            grid=grid,
            block=(256, 1, 1)
        )

        # Average pooling
        in_channels = out_channels
        out_channels = out_channels
        kernel_size = self.pool_kernel_size
        height, width = out.shape[2], out.shape[3]

        # Allocate output
        out = torch.empty(out.shape[0], out_channels, height, width, dtype=x.dtype)

        # Launch average pooling kernel
        grid = (height * width + 255) // 256
        custom_ops.avg_pool_kernel(
            in=out.contiguous().view(-1),
            out=out.contiguous().view(-1),
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            height=height,
            width=width,
            pool_kernel_size=self.pool_kernel_size,
            grid=grid,
            block=(256, 1, 1)
        )

        # Sigmoid
        height, width = out.shape[2], out.shape[3]

        # Allocate output
        out = torch.empty(out.shape[0], out_channels, height, width, dtype=x.dtype)

        # Launch sigmoid kernel
        grid = (height * width + 255) // 256
        custom_ops.sigmoid_kernel(
            in=out.contiguous().view(-1),
            out=out.contiguous().view(-1),
            height=height,
            width=width,
            grid=grid,
            block=(256, 1, 1)
        )

        # Sum over spatial dimensions
        height, width = out.shape[2], out.shape[3]

        # Allocate output
        out = torch.empty(out.shape[0], out_channels, dtype=x.dtype)

        # Launch sum kernel
        grid = (out.shape[1] + 255) // 256
        custom_ops.sum_kernel(
            in=out.contiguous().view(-1),
            out=out.contiguous().view(-1),
            height=height,
            width=width,
            grid=grid,
            block=(256, 1, 1)
        )

        return out