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
    out_d = d * stride
    out_h = h * stride
    out_w = w * stride
    # Compute the input indices
    in_d_start = max(0, out_d - padding)
    in_d_end = min(depth, out_d + kernel_size - padding)
    in_h_start = max(0, out_h - padding)
    in_h_end = min(height, out_h + kernel_size - padding)
    in_w_start = max(0, out_w - padding)
    in_w_end = min(width, out_w + kernel_size - padding)
    # Iterate over the input channels
    for in_c in range(in_channels):
        # Compute the input offset
        in_offset = in_c + in_d_start * height * width + in_h_start * width + in_w_start
        # Load input value
        val = tl.load(input_ptr + in_offset)
        # Compute the output offset
        out_offset = out_c + out_d * height * width + out_h * width + out_w
        # Accumulate the value
        tl.atomic_add(output_ptr + out_offset, val)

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
    # Compute the input indices
    in_d_start = d
    in_d_end = d + kernel_size
    in_h_start = h
    in_h_end = h + kernel_size
    in_w_start = w
    in_w_end = w + kernel_size
    # Iterate over the input channels
    for in_c in range(in_channels):
        # Compute the input offset
        in_offset = in_c + in_d_start * height * width + in_h_start * width + in_w_start
        # Load input value
        val = tl.load(input_ptr + in_offset)
        # Compute the output offset
        out_offset = out_c + out_d * height * width + out_h * width + out_w
        # Compare and update max
        if val > tl.load(output_ptr + out_offset):
            tl.atomic_max(output_ptr + out_offset, val)

# Triton kernel for sum over channel dimension
@triton.jit
def sum_channels_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, depth, height, width,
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
    # Iterate over the input channels
    for in_c in range(in_channels):
        # Compute the input offset
        in_offset = in_c + in_d_start * height * width + in_h_start * width + in_w_start
        # Load input value
        val = tl.load(input_ptr + in_offset)
        # Compute the output offset
        out_offset = out_d * height * width + out_h * width + out_w
        # Accumulate the value
        tl.atomic_add(output_ptr + out_offset, val)

# Custom CUDA C++ kernel for 3D transposed convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <stdio.h>

__global__ void conv_transpose3d_kernel(
    const float* input, float* output,
    int in_channels, int out_channels, int kernel_size, int stride, int padding,
    int batch_size, int depth, int height, int width
) {
    int batch = blockIdx.x;
    int out_c = threadIdx.x;
    int out_d = threadIdx.y;
    int out_h = threadIdx.z;
    int out_w = threadIdx.w;

    int in_d_start = max(0, out_d * stride - padding);
    int in_d_end = min(depth, out_d * stride + kernel_size - padding);
    int in_h_start = max(0, out_h * stride - padding);
    int in_h_end = min(height, out_h * stride + kernel_size - padding);
    int in_w_start = max(0, out_w * stride - padding);
    int in_w_end = min(width, out_w * stride + kernel_size - padding);

    int in_offset = in_c + in_d_start * height * width + in_h_start * width + in_w_start;
    int out_offset = out_c + out_d * height * width + out_h * width + out_w;

    float val = input[in_offset];
    output[out_offset] += val;
}
"""

# Custom CUDA C++ kernel for max pooling
cpp_sources += """
__global__ void max_pool3d_kernel(
    const float* input, float* output,
    int in_channels, int out_channels, int kernel_size, int stride,
    int batch_size, int depth, int height, int width
) {
    int batch = blockIdx.x;
    int out_c = threadIdx.x;
    int out_d = threadIdx.y;
    int out_h = threadIdx.z;
    int out_w = threadIdx.w;

    int in_d_start = out_d * stride;
    int in_d_end = out_d * stride + kernel_size;
    int in_h_start = out_h * stride;
    int in_h_end = out_h * stride + kernel_size;
    int in_w_start = out_w * stride;
    int in_w_end = out_w * stride + kernel_size;

    int in_offset = in_c + in_d_start * height * width + in_h_start * width + in_w_start;
    int out_offset = out_c + out_d * height * width + out_h * width + out_w;

    float val = input[in_offset];
    if (val > output[out_offset]) {
        output[out_offset] = val;
    }
}
"""

# Custom CUDA C++ kernel for sum over channel dimension
cpp_sources += """
__global__ void sum_channels_kernel(
    const float* input, float* output,
    int in_channels, int out_channels, int depth, int height, int width
) {
    int batch = blockIdx.x;
    int out_d = threadIdx.x;
    int out_h = threadIdx.y;
    int out_w = threadIdx.z;

    int in_offset = threadIdx.x + out_d * height * width + out_h * width + out_w;
    int out_offset = out_d * height * width + out_h * width + out_w;

    float val = input[in_offset];
    output[out_offset] += val;
}
"""

# Load the CUDA C++ kernels
load_inline(
    name="custom_kernels",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["conv_transpose3d_kernel", "max_pool3d_kernel", "sum_channels_kernel"],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x):
        # 3D Transposed Convolution
        batch_size, in_channels, depth, height, width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding

        # Allocate output
        output = torch.zeros(
            batch_size, out_channels, depth, height, width,
            dtype=x.dtype, device=x.device
        )

        # Launch 3D Transposed Convolution kernel
        grid = (batch_size, out_channels, 1, 1, 1)
        conv_transpose3d_kernel[grid](x, output, in_channels, out_channels, kernel_size, stride, padding, batch_size, depth, height, width)

        # Max Pooling 1 (kernel_size=2)
        output = torch.nn.functional.max_pool3d(output, kernel_size=2, stride=2)

        # Max Pooling 2 (kernel_size=3)
        output = torch.nn.functional.max_pool3d(output, kernel_size=3, stride=3)

        # Sum over channel dimension
        output = torch.sum(output, dim=1, keepdim=True)

        return output