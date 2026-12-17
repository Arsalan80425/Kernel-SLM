import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 2D convolution
@triton.jit
def conv2d_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, kernel_h, kernel_w,
    stride_h, stride_w, padding_h, padding_w,
    dilation_h, dilation_w,
    batch_size, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off_out = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    out_h = (off_out // (width * out_channels)) % height
    out_w = (off_out // out_channels) % width
    out_c = off_out % out_channels

    # Compute the corresponding input position
    in_h = out_h * stride_h - padding_h
    in_w = out_w * stride_w - padding_w
    in_c = out_c

    # Initialize output
    output = tl.zeros([BLOCK_SIZE], dtype=tl.float32)

    # Iterate over input channels
    for in_c in range(in_channels):
        # Compute the input offset
        in_offset = (in_c * height * width + in_h * width + in_w)
        in_ptr = input_ptr + in_offset

        # Load the input value
        val = tl.load(in_ptr, mask=tl.arange(0, BLOCK_SIZE) < height * width, other=0.0)

        # Accumulate into output
        output += val

    # Store the output
    tl.store(output_ptr + off_out, output)

# Custom CUDA C++ kernel for 2D convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <stdio.h>

__global__ void conv2d_kernel(
    const float* input,
    float* output,
    int in_channels, int out_channels, int kernel_h, int kernel_w,
    int stride_h, int stride_w, int padding_h, int padding_w,
    int dilation_h, int dilation_w,
    int batch_size, int height, int width)
{
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int off_out = pid;
    int out_h = (off_out / (width * out_channels)) % height;
    int out_w = (off_out / out_channels) % width;
    int out_c = off_out % out_channels;

    int in_h = out_h * stride_h - padding_h;
    int in_w = out_w * stride_w - padding_w;
    int in_c = out_c;

    float val = 0.0f;
    for (int c = 0; c < in_channels; c++) {
        int in_offset = c * height * width + in_h * width + in_w;
        val += input[in_offset];
    }
    output[off_out] = val;
}
"""

# Load the CUDA C++ kernel
conv2d_cuda = load_inline(
    name="conv2d_cuda",
    cpp_sources=cpp_sources,
    cuda_sources=[],
    functions=["conv2d_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.bias = bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, in_channels, height, width = x.shape
        kernel_h, kernel_w = self.kernel_size
        stride_h, stride_w = self.stride, self.stride
        padding_h, padding_w = self.padding, self.padding
        dilation_h, dilation_w = self.dilation, self.dilation

        # Compute output dimensions
        out_h = (height + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) // stride_h + 1
        out_w = (width + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) // stride_w + 1

        # Allocate output tensor
        output = torch.empty((batch_size, self.out_channels, out_h, out_w), dtype=x.dtype, device=x.device)

        # Launch Triton kernel
        grid = (output.numel() + 1023) // 1024
        conv2d_kernel[grid, 1024](input_ptr=x.data_ptr(), output_ptr=output.data_ptr(),
                                   in_channels=self.in_channels, out_channels=self.out_channels,
                                   kernel_h=kernel_h, kernel_w=kernel_w,
                                   stride_h=stride_h, stride_w=stride_w,
                                   padding_h=padding_h, padding_w=padding_w,
                                   dilation_h=dilation_h, dilation_w=dilation_w,
                                   batch_size=batch_size, height=height, width=width,
                                   BLOCK_SIZE=1024)

        # Launch CUDA C++ kernel
        # conv2d_cuda((output.numel() + 1023) // 1024, 1024,
        #             x.data_ptr(), output.data_ptr(),
        #             self.in_channels, self.out_channels, kernel_h, kernel_w,
        #             stride_h, stride_w, padding_h, padding_w,
        #             dilation_h, dilation_w, batch_size, height, width)

        return output