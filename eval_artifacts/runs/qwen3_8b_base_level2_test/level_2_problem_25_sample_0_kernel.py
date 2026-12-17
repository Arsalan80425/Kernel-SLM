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

    # Load input data
    in_data = tl.load(in_ptr + offset, mask=block_mask, other=0.0)
    in_data = tl.reshape(in_data, (BLOCK_SIZE,))

    # Compute the convolution
    out_data = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for k in range(kernel_size):
        out_data += in_data[k] * tl.ones((BLOCK_SIZE,), dtype=tl.float32)

    # Store output data
    tl.store(out_ptr + offset, out_data, mask=block_mask)

# Triton kernel for min operation
@triton.jit
def min_kernel(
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

    # Load input data
    in_data = tl.load(in_ptr + offset, mask=block_mask, other=0.0)
    in_data = tl.reshape(in_data, (BLOCK_SIZE,))

    # Compute the minimum
    min_val = tl.reduce(in_data, axis=0, reduction=tl.min)

    # Store output data
    tl.store(out_ptr + offset, min_val, mask=block_mask)

# Triton kernel for tanh
@triton.jit
def tanh_kernel(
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

    # Load input data
    in_data = tl.load(in_ptr + offset, mask=block_mask, other=0.0)
    in_data = tl.reshape(in_data, (BLOCK_SIZE,))

    # Compute tanh
    out_data = tl.tanh(in_data)

    # Store output data
    tl.store(out_ptr + offset, out_data, mask=block_mask)

# Custom CUDA C++ kernel for convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>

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
    if (idx >= height * width) return;

    int h = idx / width;
    int w = idx % width;

    float val = 0.0f;
    for (int c = 0; c < in_channels; ++c) {
        for (int k = 0; k < kernel_size; ++k) {
            int h_in = h + k;
            int w_in = w + k;
            if (h_in >= 0 && h_in < height && w_in >= 0 && w_in < width) {
                val += in[c * height * width + h_in * width + w_in];
            }
        }
    }
    out[h * width + w] = val;
}
"""

# Custom CUDA C++ kernel for min operation
cpp_sources += """
__global__ void min_kernel(
    const float* in,
    float* out,
    int height,
    int width
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= height * width) return;

    int h = idx / width;
    int w = idx % width;

    float min_val = FLT_MAX;
    for (int c = 0; c < height; ++c) {
        float val = in[c * width + w];
        if (val < min_val) {
            min_val = val;
        }
    }
    out[h * width + w] = min_val;
}
"""

# Custom CUDA C++ kernel for tanh
cpp_sources += """
__global__ void tanh_kernel(
    const float* in,
    float* out,
    int height,
    int width
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= height * width) return;

    int h = idx / width;
    int w = idx % width;

    float val = in[h * width + w];
    out[h * width + w] = tanh(val);
}
"""

# Load the CUDA C++ kernels
load_inline(
    name="custom_kernels",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["conv_kernel", "min_kernel", "tanh_kernel"],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = 1
        self.padding = 0

    def forward(self, x):
        # Convolution
        batch_size, in_channels, height, width = x.shape
        out_height = (height + 2 * self.padding - self.kernel_size) // self.stride + 1
        out_width = (width + 2 * self.padding - self.kernel_size) // self.stride + 1
        out = torch.empty(batch_size, self.out_channels, out_height, out_width, device=x.device, dtype=x.dtype)

        # Launch convolution kernel
        grid = (out_height * out_width, )
        conv_kernel[grid](x, out, self.in_channels, self.out_channels, self.kernel_size, height, width, self.stride, self.padding)

        # Minimum operation
        out = torch.empty(batch_size, 1, out_height, out_width, device=x.device, dtype=x.dtype)
        min_kernel[grid](out, out, out_height, out_width)

        # Tanh
        tanh_kernel[grid](out, out, out_height, out_width)

        return out