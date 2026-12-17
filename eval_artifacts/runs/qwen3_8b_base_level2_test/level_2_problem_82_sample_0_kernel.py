import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for convolution
@triton.jit
def conv_kernel(
    in_ptr, out_ptr, bias_ptr,
    in_channels, out_channels, kernel_size,
    height, width,
    stride, padding,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off_out = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    out_h = (off_out // (width * out_channels)) % height
    out_w = (off_out // out_channels) % width
    out_c = off_out % out_channels

    # Compute the corresponding input positions
    in_h = out_h * stride - padding
    in_w = out_w * stride - padding
    in_c = out_c

    # Initialize output
    out_val = tl.zeros([BLOCK_SIZE], dtype=tl.float32)

    # Iterate over input channels
    for in_c in range(in_channels):
        # Compute the input offset
        in_offset = in_c * height * width + in_h * width + in_w
        in_val = tl.load(in_ptr + in_offset, mask=tl.arange(0, BLOCK_SIZE) < height * width, other=0.0)
        # Compute the convolution
        conv_val = tl.sum(in_val * tl.ones([BLOCK_SIZE], dtype=tl.float32), axis=0)
        # Accumulate to output
        out_val += conv_val

    # Apply bias
    bias_val = tl.load(bias_ptr + out_c, other=0.0)
    out_val += bias_val

    # Store output
    tl.store(out_ptr + off_out, out_val, mask=off_out < height * width * out_channels)

# Triton kernel for tanh
@triton.jit
def tanh_kernel(
    in_ptr, out_ptr,
    height, width, out_channels,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    off_out = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    out_h = (off_out // (width * out_channels)) % height
    out_w = (off_out // out_channels) % width
    out_c = off_out % out_channels

    in_val = tl.load(in_ptr + off_out, other=0.0)
    out_val = tl.tanh(in_val)
    tl.store(out_ptr + off_out, out_val)

# Triton kernel for scaling
@triton.jit
def scale_kernel(
    in_ptr, out_ptr,
    scaling_factor,
    height, width, out_channels,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    off_out = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    out_h = (off_out // (width * out_channels)) % height
    out_w = (off_out // out_channels) % width
    out_c = off_out % out_channels

    in_val = tl.load(in_ptr + off_out, other=0.0)
    out_val = in_val * scaling_factor
    tl.store(out_ptr + off_out, out_val)

# Triton kernel for max pooling
@triton.jit
def max_pool_kernel(
    in_ptr, out_ptr,
    pool_kernel_size,
    height, width, out_channels,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    off_out = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    out_h = (off_out // (width * out_channels)) % height
    out_w = (off_out // out_channels) % width
    out_c = off_out % out_channels

    # Compute the input region for max pooling
    in_h_start = out_h * pool_kernel_size
    in_h_end = in_h_start + pool_kernel_size
    in_w_start = out_w * pool_kernel_size
    in_w_end = in_w_start + pool_kernel_size

    # Initialize max value
    max_val = -float('inf')

    # Iterate over the input region
    for in_h in range(in_h_start, in_h_end):
        for in_w in range(in_w_start, in_w_end):
            in_offset = out_c * height * width + in_h * width + in_w
            in_val = tl.load(in_ptr + in_offset, other=0.0)
            if in_val > max_val:
                max_val = in_val

    tl.store(out_ptr + off_out, max_val)

# Custom CUDA C++ kernel for convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void conv_kernel(
    const float* in,
    float* out,
    const float* bias,
    int in_channels,
    int out_channels,
    int kernel_size,
    int height,
    int width,
    int stride,
    int padding
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int out_c = pid % out_channels;
    int out_h = (pid / out_channels) % height;
    int out_w = (pid / (out_channels * height)) % width;

    float val = 0.0f;
    for (int in_c = 0; in_c < in_channels; ++in_c) {
        int in_h = out_h * stride - padding;
        int in_w = out_w * stride - padding;
        int in_offset = in_c * height * width + in_h * width + in_w;
        val += in[in_offset];
    }
    val += bias[out_c];
    out[pid] = val;
}
"""

# Custom CUDA C++ kernel for tanh
cpp_sources += """
__global__ void tanh_kernel(
    const float* in,
    float* out,
    int height,
    int width,
    int out_channels
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int out_c = pid % out_channels;
    int out_h = (pid / out_channels) % height;
    int out_w = (pid / (out_channels * height)) % width;

    out[pid] = tanh(in[pid]);
}
"""

# Custom CUDA C++ kernel for scaling
cpp_sources += """
__global__ void scale_kernel(
    const float* in,
    float* out,
    float scaling_factor,
    int height,
    int width,
    int out_channels
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int out_c = pid % out_channels;
    int out_h = (pid / out_channels) % height;
    int out_w = (pid / (out_channels * height)) % width;

    out[pid] = in[pid] * scaling_factor;
}
"""

# Custom CUDA C++ kernel for max pooling
cpp_sources += """
__global__ void max_pool_kernel(
    const float* in,
    float* out,
    int pool_kernel_size,
    int height,
    int width,
    int out_channels
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int out_c = pid % out_channels;
    int out_h = (pid / out_channels) % height;
    int out_w = (pid / (out_channels * height)) % width;

    float max_val = -INFINITY;
    for (int in_h = out_h * pool_kernel_size; in_h < (out_h + 1) * pool_kernel_size; ++in_h) {
        for (int in_w = out_w * pool_kernel_size; in_w < (out_w + 1) * pool_kernel_size; ++in_w) {
            int in_offset = out_c * height * width + in_h * width + in_w;
            float val = in[in_offset];
            if (val > max_val) {
                max_val = val;
            }
        }
    }
    out[pid] = max_val;
}
"""

# Load the CUDA C++ kernels
custom_ops = load_inline(
    name="custom_ops",
    cpp_sources=cpp_sources,
    functions=[
        "conv_kernel",
        "tanh_kernel",
        "scale_kernel",
        "max_pool_kernel"
    ],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor, bias_shape, pool_kernel_size):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.scaling_factor = scaling_factor
        self.bias_shape = bias_shape
        self.pool_kernel_size = pool_kernel_size
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        # Convolution
        batch_size, in_channels, height, width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = 1
        padding = (kernel_size - 1) // 2

        # Allocate output
        out = torch.empty_like(x)

        # Launch convolution kernel
        grid = (batch_size * out_channels * height * width + 255) // 256
        custom_ops.conv_kernel[grid, 256](
            x, out, self.bias,
            self.in_channels, self.out_channels, self.kernel_size,
            height, width,
            stride, padding
        )

        # Tanh activation
        out = torch.empty_like(out)
        grid = (batch_size * out_channels * height * width + 255) // 256
        custom_ops.tanh_kernel[grid, 256](
            out, out,
            height, width, self.out_channels
        )

        # Scaling
        out = torch.empty_like(out)
        grid = (batch_size * out_channels * height * width + 255) // 256
        custom_ops.scale_kernel[grid, 256](
            out, out,
            self.scaling_factor,
            height, width, self.out_channels
        )

        # Bias addition
        out = torch.empty_like(out)
        grid = (batch_size * out_channels * height * width + 255) // 256
        custom_ops.conv_kernel[grid, 256](
            out, out, self.bias,
            self.in_channels, self.out_channels, self.kernel_size,
            height, width,
            stride, padding
        )

        # Max-pooling
        out = torch.empty((batch_size, self.out_channels, height // self.pool_kernel_size, width // self.pool_kernel_size), dtype=x.dtype)
        grid = (batch_size * self.out_channels * (height // self.pool_kernel_size) * (width // self.pool_kernel_size) + 255) // 256
        custom_ops.max_pool_kernel[grid, 256](
            out, out,
            self.pool_kernel_size,
            height, width, self.out_channels
        )

        return out