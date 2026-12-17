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
    # Compute the position in the output
    pid = tl.program_id(0)
    off = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    off = off.to(tl.int64)
    out_idx = off
    out_h = out_idx // (out_channels * width)
    out_w = (out_idx // out_channels) % width
    out_c = out_idx % out_channels

    # Compute the input indices
    in_h = out_h * stride - padding
    in_w = out_w * stride - padding
    in_c = out_c

    # Initialize output
    out_val = 0.0
    for k in range(kernel_size):
        for i in range(kernel_size):
            in_idx = (in_c * height * width + in_h + i * height + in_w + k * width) * batch_size
            in_val = tl.load(in_ptr + in_idx)
            out_val += in_val

    tl.store(out_ptr + out_idx, out_val)

# Triton kernel for average pooling
@triton.jit
def avgpool_kernel(
    in_ptr, out_ptr,
    in_channels, out_channels, kernel_size,
    batch_size, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    off = off.to(tl.int64)
    out_idx = off
    out_c = out_idx % out_channels
    out_h = (out_idx // out_channels) % height
    out_w = out_idx // (out_channels * height)

    # Compute the input indices
    in_c = out_c
    in_h = out_h * kernel_size
    in_w = out_w * kernel_size

    # Initialize sum and count
    sum_val = 0.0
    count = 0
    for k in range(kernel_size):
        for i in range(kernel_size):
            in_idx = (in_c * height * width + in_h + i * height + in_w + k * width) * batch_size
            in_val = tl.load(in_ptr + in_idx)
            sum_val += in_val
            count += 1

    avg_val = sum_val / count
    tl.store(out_ptr + out_idx, avg_val)

# Triton kernel for tanh
@triton.jit
def tanh_kernel(
    in_ptr, out_ptr,
    batch_size, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    off = off.to(tl.int64)
    out_idx = off

    # Compute the input index
    in_idx = out_idx

    # Load input value
    in_val = tl.load(in_ptr + in_idx)

    # Compute tanh
    tanh_val = (2.0 / (1.0 + tl.exp(-2.0 * in_val))) - 1.0

    # Store output
    tl.store(out_ptr + out_idx, tanh_val)

# Triton kernel for subtraction
@triton.jit
def subtract_kernel(
    in_ptr, out_ptr,
    value,
    batch_size, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    off = off.to(tl.int64)
    out_idx = off

    # Load input value
    in_val = tl.load(in_ptr + out_idx)

    # Subtract value
    out_val = in_val - value

    # Store output
    tl.store(out_ptr + out_idx, out_val)

# Custom CUDA C++ kernel for convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <math_constants.h>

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
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= batch_size * height * width * out_channels) return;

    int out_c = idx % out_channels;
    int out_h = (idx / out_channels) % height;
    int out_w = (idx / (out_channels * height)) % width;
    int out_idx = idx;

    float val = 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
        for (int i = 0; i < kernel_size; ++i) {
            int in_c = out_c;
            int in_h = out_h * stride - padding + i;
            int in_w = out_w * stride - padding + k;
            if (in_h >= 0 && in_h < height && in_w >= 0 && in_w < width) {
                int in_idx = in_c * height * width + in_h * width + in_w;
                val += in[in_idx * batch_size];
            }
        }
    }
    out[out_idx] = val;
}
"""

# Custom CUDA C++ kernel for average pooling
cuda_sources = """
#include <cuda_runtime.h>
#include <math_constants.h>

__global__ void avgpool_kernel(
    const float* in,
    float* out,
    int in_channels,
    int out_channels,
    int kernel_size,
    int batch_size,
    int height,
    int width
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= batch_size * height * width * out_channels) return;

    int out_c = idx % out_channels;
    int out_h = (idx / out_channels) % height;
    int out_w = (idx / (out_channels * height)) % width;
    int out_idx = idx;

    float sum = 0.0f;
    int count = 0;
    for (int k = 0; k < kernel_size; ++k) {
        for (int i = 0; i < kernel_size; ++i) {
            int in_c = out_c;
            int in_h = out_h * kernel_size + i;
            int in_w = out_w * kernel_size + k;
            if (in_h >= 0 && in_h < height && in_w >= 0 && in_w < width) {
                int in_idx = in_c * height * width + in_h * width + in_w;
                sum += in[in_idx * batch_size];
                count++;
            }
        }
    }
    out[out_idx] = sum / count;
}
"""

# Custom CUDA C++ kernel for tanh
cuda_sources_tanh = """
#include <cuda_runtime.h>
#include <math_constants.h>

__global__ void tanh_kernel(
    const float* in,
    float* out,
    int batch_size,
    int height,
    int width
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= batch_size * height * width) return;

    float in_val = in[idx];
    float tanh_val = (2.0f / (1.0f + __expf(-2.0f * in_val))) - 1.0f;
    out[idx] = tanh_val;
}
"""

# Custom CUDA C++ kernel for subtraction
cuda_sources_subtract = """
#include <cuda_runtime.h>
#include <math_constants.h>

__global__ void subtract_kernel(
    const float* in,
    float* out,
    float value,
    int batch_size,
    int height,
    int width
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= batch_size * height * width) return;

    float in_val = in[idx];
    float out_val = in_val - value;
    out[idx] = out_val;
}
"""

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, subtract1_value, subtract2_value, kernel_size_pool):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.subtract1_value = subtract1_value
        self.subtract2_value = subtract2_value
        self.kernel_size_pool = kernel_size_pool

    def forward(self, x):
        # Convolution
        batch_size, in_channels, height, width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = 1
        padding = 1

        # Allocate output
        out_conv = torch.empty(batch_size, out_channels, height, width, device=x.device, dtype=x.dtype)

        # Launch convolution kernel
        grid = (batch_size * height * width * out_channels + 255) // 256
        conv_kernel[grid, 256](x, out_conv, self.in_channels, self.out_channels, self.kernel_size,
                               stride, padding, batch_size, height, width)

        # Subtraction 1
        out_sub1 = torch.empty_like(out_conv)
        subtract_kernel[grid, 256](out_conv, out_sub1, self.subtract1_value, batch_size, height, width)

        # Tanh
        out_tanh = torch.empty_like(out_sub1)
        tanh_kernel[grid, 256](out_sub1, out_tanh, batch_size, height, width)

        # Subtraction 2
        out_sub2 = torch.empty_like(out_tanh)
        subtract_kernel[grid, 256](out_tanh, out_sub2, self.subtract2_value, batch_size, height, width)

        # Average Pooling
        out_pool = torch.empty(batch_size, out_channels, height // self.kernel_size_pool, width // self.kernel_size_pool,
                              device=x.device, dtype=x.dtype)

        # Launch average pooling kernel
        grid = (batch_size * height // self.kernel_size_pool * width // self.kernel_size_pool * out_channels + 255) // 256
        avgpool_kernel[grid, 256](out_sub2, out_pool, self.in_channels, self.out_channels, self.kernel_size_pool,
                                 batch_size, height, width)

        return out_pool