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
    batch, height, width,
    stride, padding,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position within the block
    pid = tl.program_id(axis=0)
    block_id = pid // (width // BLOCK_SIZE)
    block_idx = pid % (width // BLOCK_SIZE)

    # Compute the offset in the output
    out_h = block_id // (height // BLOCK_SIZE)
    out_w = block_id % (height // BLOCK_SIZE)
    out_idx = out_h * (width // BLOCK_SIZE) + out_w

    # Compute the offset in the input
    in_h = out_h * stride - padding
    in_w = out_w * stride - padding

    # Compute the offset in the output
    out_offset = out_idx * out_channels * (width // BLOCK_SIZE) * (height // BLOCK_SIZE)
    in_offset = in_h * width + in_w

    # Load input data
    in_data = tl.load(in_ptr + in_offset, mask=tl.arange(0, BLOCK_SIZE) < in_channels)

    # Perform convolution
    out_data = tl.sum(in_data * tl.arange(0, kernel_size), axis=1)

    # Store output data
    tl.store(out_ptr + out_offset, out_data)

# Triton kernel for group normalization
@triton.jit
def group_norm_kernel(
    in_ptr, out_ptr,
    in_channels, out_channels, num_groups,
    batch, height, width,
    eps,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position within the block
    pid = tl.program_id(axis=0)
    block_id = pid // (width // BLOCK_SIZE)
    block_idx = pid % (width // BLOCK_SIZE)

    # Compute the offset in the output
    out_h = block_id // (height // BLOCK_SIZE)
    out_w = block_id % (height // BLOCK_SIZE)
    out_idx = out_h * (width // BLOCK_SIZE) + out_w

    # Compute the offset in the input
    in_h = out_h
    in_w = out_w

    # Compute the offset in the output
    out_offset = out_idx * out_channels * (width // BLOCK_SIZE) * (height // BLOCK_SIZE)
    in_offset = in_h * width + in_w

    # Load input data
    in_data = tl.load(in_ptr + in_offset, mask=tl.arange(0, BLOCK_SIZE) < in_channels)

    # Compute mean and variance
    mean = tl.sum(in_data) / BLOCK_SIZE
    var = tl.sum((in_data - mean) ** 2) / BLOCK_SIZE

    # Normalize
    out_data = (in_data - mean) / tl.sqrt(var + eps)

    # Store output data
    tl.store(out_ptr + out_offset, out_data)

# Triton kernel for max pooling
@triton.jit
def maxpool_kernel(
    in_ptr, out_ptr,
    in_channels, out_channels, kernel_size,
    batch, height, width,
    stride, padding,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position within the block
    pid = tl.program_id(axis=0)
    block_id = pid // (width // BLOCK_SIZE)
    block_idx = pid % (width // BLOCK_SIZE)

    # Compute the offset in the output
    out_h = block_id // (height // BLOCK_SIZE)
    out_w = block_id % (height // BLOCK_SIZE)
    out_idx = out_h * (width // BLOCK_SIZE) + out_w

    # Compute the offset in the input
    in_h = out_h * stride - padding
    in_w = out_w * stride - padding

    # Compute the offset in the output
    out_offset = out_idx * out_channels * (width // BLOCK_SIZE) * (height // BLOCK_SIZE)
    in_offset = in_h * width + in_w

    # Load input data
    in_data = tl.load(in_ptr + in_offset, mask=tl.arange(0, BLOCK_SIZE) < in_channels)

    # Perform max pooling
    out_data = tl.max(in_data)

    # Store output data
    tl.store(out_ptr + out_offset, out_data)

# Triton kernel for clamping
@triton.jit
def clamp_kernel(
    in_ptr, out_ptr,
    in_channels, out_channels, kernel_size,
    batch, height, width,
    clamp_min, clamp_max,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position within the block
    pid = tl.program_id(axis=0)
    block_id = pid // (width // BLOCK_SIZE)
    block_idx = pid % (width // BLOCK_SIZE)

    # Compute the offset in the output
    out_h = block_id // (height // BLOCK_SIZE)
    out_w = block_id % (height // BLOCK_SIZE)
    out_idx = out_h * (width // BLOCK_SIZE) + out_w

    # Compute the offset in the input
    in_h = out_h
    in_w = out_w

    # Compute the offset in the output
    out_offset = out_idx * out_channels * (width // BLOCK_SIZE) * (height // BLOCK_SIZE)
    in_offset = in_h * width + in_w

    # Load input data
    in_data = tl.load(in_ptr + in_offset, mask=tl.arange(0, BLOCK_SIZE) < in_channels)

    # Clamp values
    out_data = tl.where(in_data < clamp_min, clamp_min, in_data)
    out_data = tl.where(out_data > clamp_max, clamp_max, out_data)

    # Store output data
    tl.store(out_ptr + out_offset, out_data)

# Custom CUDA C++ kernel for scaling
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void scale_kernel(
    const half* in,
    half* out,
    const half* scale,
    int batch,
    int in_channels,
    int height,
    int width,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int num_groups,
    int scale_shape,
    float clamp_min,
    float clamp_max
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= batch * in_channels * height * width) return;

    int b = idx / (in_channels * height * width);
    int c = (idx / (height * width)) % in_channels;
    int h = (idx / width) % height;
    int w = idx % width;

    int out_c = c % out_channels;
    int out_h = h / stride - padding;
    int out_w = w / stride - padding;

    if (out_h < 0 || out_h >= height / stride || out_w < 0 || out_w >= width / stride) return;

    int out_idx = b * out_channels * (height / stride) * (width / stride) + out_h * (width / stride) + out_w;
    int in_idx = b * in_channels * height * width + c * height * width + h * width + w;

    out[out_idx] = __half2half_rn(__float2half((float)in[in_idx] * (float)scale[out_c]));
}
"""

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups, scale_shape, maxpool_kernel_size, clamp_min, clamp_max):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.num_groups = num_groups
        self.scale_shape = scale_shape
        self.maxpool_kernel_size = maxpool_kernel_size
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

        # Register custom kernels
        self.conv_kernel = conv_kernel
        self.group_norm_kernel = group_norm_kernel
        self.maxpool_kernel = maxpool_kernel
        self.clamp_kernel = clamp_kernel

        # Register scaling kernel
        self.scale_kernel = load_inline(
            name="scale_kernel",
            cpp_sources=cpp_sources,
            functions=["scale_kernel"],
            verbose=False
        )

    def forward(self, x):
        # Convolution
        batch, in_channels, height, width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = 1
        padding = (kernel_size - 1) // 2

        # Allocate output
        out = torch.empty_like(x)

        # Launch convolution kernel
        grid = (width // 128 + 1, 1, 1)
        self.conv_kernel[grid](x, out, in_channels, out_channels, kernel_size, batch, height, width, stride, padding, 128)

        # Group normalization
        eps = 1e-5
        out = torch.empty_like(out)
        grid = (width // 128 + 1, 1, 1)
        self.group_norm_kernel[grid](x, out, in_channels, out_channels, self.num_groups, batch, height, width, eps, 128)

        # Scaling
        scale = torch.ones(self.scale_shape, dtype=x.dtype, device=x.device)
        grid = (batch * in_channels * height * width + 127) // 128 + 1
        self.scale_kernel[grid](x, out, scale, batch, in_channels, height, width, out_channels, kernel_size, stride, padding, self.num_groups, self.scale_shape, self.clamp_min, self.clamp_max)

        # Max pooling
        kernel_size = self.maxpool_kernel_size
        stride = kernel_size
        padding = 0
        out = torch.empty_like(out)
        grid = (width // 128 + 1, 1, 1)
        self.maxpool_kernel[grid](x, out, in_channels, out_channels, kernel_size, batch, height, width, stride, padding, 128)

        # Clamping
        out = torch.empty_like(out)
        grid = (width // 128 + 1, 1, 1)
        self.clamp_kernel[grid](x, out, in_channels, out_channels, kernel_size, batch, height, width, self.clamp_min, self.clamp_max, 128)

        return out