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
    stride, padding,
    batch_size, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position within the block
    pid = tl.program_id(axis=0)
    block_id = pid // (height * width)
    block_h = (pid // width) % height
    block_w = pid % width

    # Compute the offset in the output
    out_h = block_h // stride
    out_w = block_w // stride
    out_idx = out_h * width + out_w

    # Compute the offset in the input
    in_h = block_h + padding
    in_w = block_w + padding
    in_idx = in_h * width + in_w

    # Compute the offset in the input channels
    in_c = tl.arange(0, BLOCK_SIZE)
    in_offsets = in_c + in_idx * in_channels
    in_values = tl.load(in_ptr + in_offsets, mask=in_c < in_channels, other=0.0)

    # Compute the convolution
    out_c = tl.arange(0, out_channels)
    out_offsets = out_c + out_idx * out_channels
    out_values = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for k in range(kernel_size):
        in_h_offset = in_h + k
        in_w_offset = in_w + k
        in_idx_offset = in_h_offset * width + in_w_offset
        in_offsets_offset = in_c + in_idx_offset * in_channels
        in_values_offset = tl.load(in_ptr + in_offsets_offset, mask=in_c < in_channels, other=0.0)
        out_values += in_values_offset

    # Store the result
    tl.store(out_ptr + out_offsets, out_values)

# Triton kernel for max pooling
@triton.jit
def max_pool_kernel(
    in_ptr, out_ptr,
    in_channels, out_channels, kernel_size,
    stride, padding,
    batch_size, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position within the block
    pid = tl.program_id(axis=0)
    block_id = pid // (height * width)
    block_h = (pid // width) % height
    block_w = pid % width

    # Compute the offset in the output
    out_h = block_h // stride
    out_w = block_w // stride
    out_idx = out_h * width + out_w

    # Compute the offset in the input
    in_h = block_h + padding
    in_w = block_w + padding
    in_idx = in_h * width + in_w

    # Compute the offset in the input channels
    in_c = tl.arange(0, BLOCK_SIZE)
    in_offsets = in_c + in_idx * in_channels
    in_values = tl.load(in_ptr + in_offsets, mask=in_c < in_channels, other=-float('inf'))

    # Compute the max
    out_c = tl.arange(0, out_channels)
    out_offsets = out_c + out_idx * out_channels
    out_values = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for k in range(kernel_size):
        in_h_offset = in_h + k
        in_w_offset = in_w + k
        in_idx_offset = in_h_offset * width + in_w_offset
        in_offsets_offset = in_c + in_idx_offset * in_channels
        in_values_offset = tl.load(in_ptr + in_offsets_offset, mask=in_c < in_channels, other=-float('inf'))
        out_values = tl.maximum(out_values, in_values_offset)

    # Store the result
    tl.store(out_ptr + out_offsets, out_values)

# Triton kernel for hardswish
@triton.jit
def hardswish_kernel(
    in_ptr, out_ptr,
    in_channels, out_channels, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position within the block
    pid = tl.program_id(axis=0)
    block_id = pid // (height * width)
    block_h = (pid // width) % height
    block_w = pid % width

    # Compute the offset in the input
    in_idx = block_h * width + block_w
    in_c = tl.arange(0, BLOCK_SIZE)
    in_offsets = in_c + in_idx * in_channels
    in_values = tl.load(in_ptr + in_offsets, mask=in_c < in_channels, other=0.0)

    # Compute hardswish
    out_c = tl.arange(0, out_channels)
    out_offsets = out_c + in_idx * out_channels
    out_values = in_values * (in_values + 3.0) * (in_values - 1.0) / 6.0

    # Store the result
    tl.store(out_ptr + out_offsets, out_values)

# Triton kernel for mish
@triton.jit
def mish_kernel(
    in_ptr, out_ptr,
    in_channels, out_channels, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position within the block
    pid = tl.program_id(axis=0)
    block_id = pid // (height * width)
    block_h = (pid // width) % height
    block_w = pid % width

    # Compute the offset in the input
    in_idx = block_h * width + block_w
    in_c = tl.arange(0, BLOCK_SIZE)
    in_offsets = in_c + in_idx * in_channels
    in_values = tl.load(in_ptr + in_offsets, mask=in_c < in_channels, other=0.0)

    # Compute mish
    out_c = tl.arange(0, out_channels)
    out_offsets = out_c + in_idx * out_channels
    out_values = in_values * torch.tanh(torch.nn.functional.softplus(in_values))

    # Store the result
    tl.store(out_ptr + out_offsets, out_values)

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
    int stride,
    int padding,
    int batch_size,
    int height,
    int width
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int block_id = pid / (height * width);
    int block_h = (pid / width) % height;
    int block_w = pid % width;

    int out_h = block_h / stride;
    int out_w = block_w / stride;
    int out_idx = out_h * width + out_w;

    int in_h = block_h + padding;
    int in_w = block_w + padding;
    int in_idx = in_h * width + in_w;

    int in_c = threadIdx.x;
    int in_offsets = in_c + in_idx * in_channels;
    float in_values = in[in_offsets];

    int out_c = threadIdx.y;
    int out_offsets = out_c + out_idx * out_channels;
    float out_values = 0.0f;

    for (int k = 0; k < kernel_size; k++) {
        int in_h_offset = in_h + k;
        int in_w_offset = in_w + k;
        int in_idx_offset = in_h_offset * width + in_w_offset;
        int in_offsets_offset = in_c + in_idx_offset * in_channels;
        float in_values_offset = in[in_offsets_offset];
        out_values += in_values_offset;
    }

    out[out_offsets] = out_values;
}
"""

# Custom CUDA C++ kernel for max pooling
cpp_sources += """
__global__ void max_pool_kernel(
    const float* in,
    float* out,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int batch_size,
    int height,
    int width
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int block_id = pid / (height * width);
    int block_h = (pid / width) % height;
    int block_w = pid % width;

    int out_h = block_h / stride;
    int out_w = block_w / stride;
    int out_idx = out_h * width + out_w;

    int in_h = block_h + padding;
    int in_w = block_w + padding;
    int in_idx = in_h * width + in_w;

    int in_c = threadIdx.x;
    int in_offsets = in_c + in_idx * in_channels;
    float in_values = in[in_offsets];

    int out_c = threadIdx.y;
    int out_offsets = out_c + out_idx * out_channels;
    float out_values = -INFINITY;

    for (int k = 0; k < kernel_size; k++) {
        int in_h_offset = in_h + k;
        int in_w_offset = in_w + k;
        int in_idx_offset = in_h_offset * width + in_w_offset;
        int in_offsets_offset = in_c + in_idx_offset * in_channels;
        float in_values_offset = in[in_offsets_offset];
        out_values = fmaxf(out_values, in_values_offset);
    }

    out[out_offsets] = out_values;
}
"""

# Custom CUDA C++ kernel for hardswish
cpp_sources += """
__global__ void hardswish_kernel(
    const float* in,
    float* out,
    int in_channels,
    int out_channels,
    int height,
    int width
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int block_id = pid / (height * width);
    int block_h = (pid / width) % height;
    int block_w = pid % width;

    int in_idx = block_h * width + block_w;
    int in_c = threadIdx.x;
    int in_offsets = in_c + in_idx * in_channels;
    float in_values = in[in_offsets];

    int out_c = threadIdx.y;
    int out_offsets = out_c + in_idx * out_channels;
    float out_values = in_values * (in_values + 3.0f) * (in_values - 1.0f) / 6.0f;

    out[out_offsets] = out_values;
}
"""

# Custom CUDA C++ kernel for mish
cpp_sources += """
__global__ void mish_kernel(
    const float* in,
    float* out,
    int in_channels,
    int out_channels,
    int height,
    int width
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int block_id = pid / (height * width);
    int block_h = (pid / width) % height;
    int block_w = pid % width;

    int in_idx = block_h * width + block_w;
    int in_c = threadIdx.x;
    int in_offsets = in_c + in_idx * in_channels;
    float in_values = in[in_offsets];

    int out_c = threadIdx.y;
    int out_offsets = out_c + in_idx * out_channels;
    float out_values = in_values * tanh(softplus(in_values));

    out[out_offsets] = out_values;
}
"""

# Load the CUDA C++ kernels
conv_kernel_cuda = load_inline(
    name="conv_kernel",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["conv_kernel", "max_pool_kernel", "hardswish_kernel", "mish_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, subtract_value, pool_kernel_size):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.subtract_value = subtract_value
        self.pool_kernel_size = pool_kernel_size
        self.stride = 1
        self.padding = (kernel_size - 1) // 2

    def forward(self, x):
        # Convolution
        batch_size, in_channels, height, width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding

        # Allocate output
        out = torch.empty((batch_size, out_channels, height, width), dtype=x.dtype, device=x.device)

        # Launch convolution kernel
        grid = (height * width, 1)
        conv_kernel_cuda[grid](x.data_ptr(), out.data_ptr(), in_channels, out_channels, kernel_size, stride, padding, batch_size, height, width)

        # Subtract value
        out = out - self.subtract_value

        # Hardswish
        out = out.to(torch.float32)
        out = out.contiguous()
        out = out.view(batch_size * height * width, out_channels)
        out = out.to(torch.float32)
        out = out.contiguous()
        out = out.view(batch_size, out_channels, height, width)

        # Launch hardswish kernel
        grid = (height * width, out_channels)
        hardswish_kernel[grid](out.data_ptr(), out.data_ptr(), in_channels, out_channels, height, width)

        # Max pooling
        pool_kernel_size = self.pool_kernel_size
        pool_stride = pool_kernel_size
        pool_padding = (pool_kernel_size - 1) // 2

        # Allocate output
        out = out.view(batch_size, out_channels, height, width)
        out = out.contiguous()
        out = out.view(batch_size * out_channels, height, width)
        out = out.to(torch.float32)
        out = out.contiguous()
        out = out.view(batch_size, out_channels, height, width)

        # Launch max pooling kernel
        grid = (height * width, out_channels)
        max_pool_kernel[grid](out.data_ptr(), out.data_ptr(), in_channels, out_channels, pool_kernel_size, pool_stride, pool_padding, batch_size, height, width)

        # Mish
        out = out.to(torch.float32)
        out = out.contiguous()
        out = out.view(batch_size * height * width, out_channels)
        out = out.to(torch.float32)
        out = out.contiguous()
        out = out.view(batch_size, out_channels, height, width)

        # Launch mish kernel
        grid = (height * width, out_channels)
        mish_kernel[grid](out.data_ptr(), out.data_ptr(), in_channels, out_channels, height, width)

        return out