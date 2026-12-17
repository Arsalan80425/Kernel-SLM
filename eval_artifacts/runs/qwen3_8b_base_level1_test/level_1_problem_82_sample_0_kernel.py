import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl

# Triton kernel for depthwise convolution
@triton.jit
def depthwise_conv_kernel(
    input_ptr, output_ptr,
    in_channels, kernel_size, stride, padding,
    batch_size, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    off = off.to(tl.int64)
    output_idx = off

    # Compute the input indices
    input_idx = output_idx
    input_idx = input_idx // (in_channels * height * width)
    batch_idx = input_idx % batch_size
    input_idx = input_idx // batch_size
    channel_idx = input_idx % in_channels
    input_idx = input_idx // in_channels
    height_idx = input_idx % height
    input_idx = input_idx // height
    width_idx = input_idx % width

    # Compute the output indices
    output_idx = batch_idx * in_channels * height * width + channel_idx * height * width + height_idx * width + width_idx

    # Compute the input indices for the kernel
    kernel_h = tl.arange(0, kernel_size)
    kernel_w = tl.arange(0, kernel_size)
    kernel_idx = kernel_h * kernel_size + kernel_w

    # Compute the input indices for the kernel
    input_h = height_idx - kernel_h + padding
    input_w = width_idx - kernel_w + padding
    input_idx = batch_idx * in_channels * height * width + channel_idx * height * width + input_h * width + input_w

    # Load input values
    input_val = tl.load(input_ptr + input_idx, mask=(input_h >= 0) & (input_h < height) & (input_w >= 0) & (input_w < width), other=0.0)

    # Apply kernel
    output_val = tl.sum(input_val * tl.ones((kernel_size * kernel_size), dtype=tl.float32), axis=0)

    # Store output
    tl.store(output_ptr + output_idx, output_val)

# Triton kernel launcher
def depthwise_conv_launcher(input, output, in_channels, kernel_size, stride, padding):
    batch_size, in_channels, height, width = input.shape
    out_channels = in_channels
    out_height = (height + 2 * padding - kernel_size) // stride + 1
    out_width = (width + 2 * padding - kernel_size) // stride + 1

    # Compute grid size
    grid_size = (out_channels * out_height * out_width + 1023) // 1024
    depthwise_conv_kernel[grid_size, 1024](input, output, in_channels, kernel_size, stride, padding, batch_size, height, width)

# Custom CUDA C++ kernel for depthwise convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <stdio.h>

__global__ void depthwise_conv_kernel(
    const float* input,
    float* output,
    int in_channels,
    int kernel_size,
    int stride,
    int padding,
    int batch_size,
    int height,
    int width
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= batch_size * in_channels * height * width) return;

    int batch_idx = idx / (in_channels * height * width);
    int channel_idx = (idx % (in_channels * height * width)) / (height * width);
    int height_idx = (idx % (height * width)) / width;
    int width_idx = idx % width;

    float val = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int input_h = height_idx - kh + padding;
            int input_w = width_idx - kw + padding;
            if (input_h >= 0 && input_h < height && input_w >= 0 && input_w < width) {
                int input_idx = batch_idx * in_channels * height * width + channel_idx * height * width + input_h * width + input_w;
                val += input[input_idx];
            }
        }
    }
    int output_idx = batch_idx * in_channels * height * width + channel_idx * height * width + height_idx * width + width_idx;
    output[output_idx] = val;
}
"""

# Load the CUDA C++ kernel
model_new_cuda = load_inline(
    name="model_new_cuda",
    cpp_sources=cpp_sources,
    functions=["depthwise_conv_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, bias: bool = False):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.bias = bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, in_channels, height, width = x.shape
        out_channels = in_channels
        out_height = (height + 2 * self.padding - self.kernel_size) // self.stride + 1
        out_width = (width + 2 * self.padding - self.kernel_size) // self.stride + 1

        output = torch.empty((batch_size, out_channels, out_height, out_width), dtype=x.dtype, device=x.device)

        # Use Triton kernel
        depthwise_conv_launcher(x, output, self.in_channels, self.kernel_size, self.stride, self.padding)

        return output