import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for depthwise convolution
@triton.jit
def depthwise_conv_kernel(
    input_ptr, output_ptr,
    in_channels, kernel_size, stride, padding, dilation,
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
    input_idx = input_idx % (in_channels * height * width)
    channel_idx = input_idx % in_channels
    input_idx = input_idx // in_channels
    input_idx = input_idx % (height * width)
    height_idx = input_idx % height
    input_idx = input_idx // height
    width_idx = input_idx

    # Compute the input indices for the kernel
    kernel_h_start = height_idx - (kernel_size // 2)
    kernel_w_start = width_idx - (kernel_size // 2)
    kernel_h_start = tl.maximum(kernel_h_start, 0)
    kernel_w_start = tl.maximum(kernel_w_start, 0)
    kernel_h_end = kernel_h_start + kernel_size
    kernel_w_end = kernel_w_start + kernel_size

    # Compute the output indices for the kernel
    output_h = height_idx
    output_w = width_idx

    # Compute the input indices for the kernel
    input_h = kernel_h_start
    input_w = kernel_w_start

    # Compute the input indices for the kernel
    input_idx = batch_idx * in_channels * height * width + channel_idx * height * width + input_h * width + input_w
    input_val = tl.load(input_ptr + input_idx, mask=tl.arange(0, BLOCK_SIZE) < in_channels * height * width, other=0.0)

    # Compute the output value
    output_val = tl.sum(input_val)

    # Store the output value
    output_idx = batch_idx * in_channels * height * width + channel_idx * height * width + output_h * width + output_w
    tl.store(output_ptr + output_idx, output_val)

# Triton kernel launcher
def depthwise_conv_launcher(
    input, output,
    in_channels, kernel_size, stride, padding, dilation,
    batch_size, height, width
):
    # Compute the number of blocks
    num_blocks = (in_channels * height * width + BLOCK_SIZE - 1) // BLOCK_SIZE

    # Launch the kernel
    grid = (num_blocks,)
    depthwise_conv_kernel[grid](
        input, output,
        in_channels, kernel_size, stride, padding, dilation,
        batch_size, height, width,
        BLOCK_SIZE
    )

# Custom CUDA C++ kernel for depthwise convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <stdio.h>

__global__ void depthwise_conv_kernel(
    const float* input,
    float* output,
    int in_channels, int kernel_size, int stride, int padding, int dilation,
    int batch_size, int height, int width,
    int block_size
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= in_channels * height * width) return;

    int batch_idx = idx / (in_channels * height * width);
    int channel_idx = (idx % (in_channels * height * width)) / (height * width);
    int input_h = (idx % (height * width)) / width;
    int input_w = idx % width;

    int output_h = input_h;
    int output_w = input_w;

    float val = 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
        int kernel_h = input_h - (kernel_size / 2) + k;
        int kernel_w = input_w - (kernel_size / 2) + k;
        if (kernel_h < 0 || kernel_h >= height || kernel_w < 0 || kernel_w >= width) continue;
        val += input[batch_idx * in_channels * height * width + channel_idx * height * width + kernel_h * width + kernel_w];
    }

    output[batch_idx * in_channels * height * width + channel_idx * height * width + output_h * width + output_w] = val;
}
"""

# Load the CUDA C++ kernel
depthwise_conv_cuda = load_inline(
    name="depthwise_conv_cuda",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["depthwise_conv_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.bias = bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, in_channels, height, width = x.shape
        if in_channels != self.in_channels:
            raise ValueError(f"Input channels {in_channels} does not match expected {self.in_channels}")
        if self.bias:
            # For simplicity, we assume bias is handled in the kernel
            pass

        # Allocate output tensor
        output = torch.empty_like(x)

        # Launch the kernel
        if torch.is_bfloat16(x.dtype):
            # Use Triton kernel for BF16
            depthwise_conv_launcher(
                x.to(torch.float32), output.to(torch.float32),
                self.in_channels, self.kernel_size, self.stride, self.padding, self.dilation,
                batch_size, height, width
            )
            output = output.to(torch.bfloat16)
        else:
            # Use CUDA C++ kernel for FP32
            depthwise_conv_cuda(
                input=x.contiguous().view(-1),
                output=output.contiguous().view(-1),
                in_channels=self.in_channels,
                kernel_size=self.kernel_size,
                stride=self.stride,
                padding=self.padding,
                dilation=self.dilation,
                batch_size=batch_size,
                height=height,
                width=width,
                block_size=1024
            )

        return output