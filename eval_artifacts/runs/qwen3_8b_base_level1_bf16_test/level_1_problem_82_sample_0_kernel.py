import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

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
    input_h = height_idx + kernel_h - padding
    input_w = width_idx + kernel_w - padding
    input_idx = batch_idx * in_channels * height * width + channel_idx * height * width + input_h * width + input_w

    # Load input values
    input_val = tl.load(input_ptr + input_idx, mask=kernel_idx < in_channels * height * width, other=0.0)

    # Compute the output value
    output_val = tl.sum(input_val)

    # Store output value
    tl.store(output_ptr + output_idx, output_val)

# Triton kernel launcher
def depthwise_conv_launcher(input, output, in_channels, kernel_size, stride, padding):
    batch_size = input.shape[0]
    height = input.shape[2]
    width = input.shape[3]
    output_shape = (batch_size, in_channels, height, width)
    output = output.reshape(output_shape)

    num_elements = batch_size * in_channels * height * width
    num_blocks = (num_elements + 128 - 1) // 128

    grid = (num_blocks,)
    depthwise_conv_kernel[grid](
        input, output,
        in_channels, kernel_size, stride, padding,
        batch_size, height, width,
        128
    )

# Custom CUDA C++ kernel for depthwise convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <stdio.h>

__global__ void depthwise_conv_kernel(
    const float* input,
    float* output,
    int in_channels, int kernel_size, int stride, int padding,
    int batch_size, int height, int width,
    int block_size
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int output_idx = pid;
    int batch_idx = output_idx / (in_channels * height * width);
    int channel_idx = (output_idx % (in_channels * height * width)) / (height * width);
    int height_idx = (output_idx % (height * width)) / width;
    int width_idx = output_idx % width;

    int kernel_h = threadIdx.y;
    int kernel_w = threadIdx.z;
    int kernel_idx = kernel_h * kernel_size + kernel_w;

    int input_h = height_idx + kernel_h - padding;
    int input_w = width_idx + kernel_w - padding;
    int input_idx = batch_idx * in_channels * height * width + channel_idx * height * width + input_h * width + input_w;

    float val = 0.0f;
    if (input_idx >= 0 && input_idx < batch_size * in_channels * height * width) {
        val = input[input_idx];
    }

    int output_idx_kernel = batch_idx * in_channels * height * width + channel_idx * height * width + height_idx * width + width_idx;
    output[output_idx_kernel] = val;
}

__global__ void depthwise_conv_launcher(
    const float* input,
    float* output,
    int in_channels, int kernel_size, int stride, int padding,
    int batch_size, int height, int width,
    int block_size
) {
    int num_elements = batch_size * in_channels * height * width;
    int num_blocks = (num_elements + block_size - 1) / block_size;
    int grid_size = num_blocks;
    int block_size_3d = block_size;
    int block_size_2d = block_size_3d * block_size_3d;
    int block_size_1d = block_size_3d * block_size_3d * block_size_3d;

    depthwise_conv_kernel<<<grid_size, block_size_1d>>>(input, output, in_channels, kernel_size, stride, padding, batch_size, height, width, block_size_3d);
}
"""

# Load the CUDA C++ kernel
cuda_kernel = load_inline(
    name="depthwise_conv",
    cpp_sources=cpp_sources,
    functions=["depthwise_conv_launcher"],
    verbose=True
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
        # Ensure input is in BF16
        if x.dtype != torch.bfloat16:
            x = x.to(torch.bfloat16)
        
        batch_size = x.shape[0]
        height = x.shape[2]
        width = x.shape[3]
        output_shape = (batch_size, self.in_channels, height, width)
        output = torch.empty(output_shape, dtype=x.dtype, device=x.device)

        # Launch the Triton kernel
        depthwise_conv_launcher(x, output, self.in_channels, self.kernel_size, self.stride, self.padding)

        # Add bias if needed
        if self.bias:
            bias = torch.nn.Parameter(torch.zeros(self.in_channels, device=x.device, dtype=x.dtype))
            output = output + bias.view(1, -1, 1, 1)

        return output