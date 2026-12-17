import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 2D convolution
@triton.jit
def conv2d_kernel(
    input_ptr, output_ptr,
    input_channels, output_channels,
    kernel_h, kernel_w,
    stride_h, stride_w,
    padding_h, padding_w,
    dilation_h, dilation_w,
    groups,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    NUM_THREADS: tl.constexpr,
    N_CTX: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off_out = pid * N_CTX + tl.arange(0, N_CTX)
    h_out = off_out // (output_channels * width)
    w_out = (off_out // output_channels) % width
    c_out = off_out % output_channels

    # Compute the corresponding input position
    h_in = h_out * stride_h - padding_h
    w_in = w_out * stride_w - padding_w

    # Compute the range of input channels
    c_in_start = c_out * input_channels // output_channels
    c_in_end = (c_out + 1) * input_channels // output_channels
    c_in = tl.arange(0, GROUP_SIZE)

    # Compute the range of kernel positions
    h_k = tl.arange(0, kernel_h)
    w_k = tl.arange(0, kernel_w)

    # Load input data
    input = tl.load(input_ptr + (h_in + h_k) * width * input_channels + (w_in + w_k) * input_channels + c_in_start + c_in, mask=(h_in + h_k < height) & (w_in + w_k < width) & (c_in_start + c_in < input_channels), other=0.0)
    input = input * tl.exp(tl.arange(0, GROUP_SIZE) * 0.1)  # Example activation

    # Compute output
    output = tl.sum(input, axis=0)
    output = output * tl.exp(tl.arange(0, GROUP_SIZE) * 0.2)  # Example activation

    # Store output
    tl.store(output_ptr + (h_out * width + w_out) * output_channels + c_out, output)

# Triton kernel launcher
def conv2d_launcher(input, output, input_channels, output_channels, kernel_size, stride, padding, dilation, groups):
    height, width = input.shape[2], input.shape[3]
    kernel_h, kernel_w = kernel_size
    stride_h, stride_w = stride
    padding_h, padding_w = padding
    dilation_h, dilation_w = dilation

    # Compute output dimensions
    out_h = (height + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) // stride_h + 1
    out_w = (width + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) // stride_w + 1

    # Compute grid size
    grid_size = (output_channels * out_h * out_w + NUM_THREADS - 1) // NUM_THREADS

    # Launch kernel
    conv2d_kernel[grid_size, NUM_THREADS](
        input, output,
        input_channels, output_channels,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        dilation_h, dilation_w,
        groups,
        BLOCK_SIZE=128,
        GROUP_SIZE=16,
        NUM_THREADS=128,
        N_CTX=128
    )

# Custom CUDA C++ kernel for 2D convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <stdio.h>

__global__ void conv2d_kernel(
    const float* input,
    float* output,
    int input_channels,
    int output_channels,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w,
    int groups,
    int width,
    int height,
    int out_h,
    int out_w
) {
    int c_out = blockIdx.x;
    int h_out = blockIdx.y;
    int w_out = blockIdx.z;

    int c_in_start = c_out * input_channels / output_channels;
    int c_in_end = (c_out + 1) * input_channels / output_channels;

    float val = 0.0f;
    for (int c_in = c_in_start; c_in < c_in_end; c_in++) {
        int h_in = h_out * stride_h - padding_h;
        int w_in = w_out * stride_w - padding_w;

        for (int kh = 0; kh < kernel_h; kh++) {
            for (int kw = 0; kw < kernel_w; kw++) {
                int h = h_in + kh * dilation_h;
                int w = w_in + kw * dilation_w;
                if (h >= 0 && h < height && w >= 0 && w < width) {
                    val += input[(h * width + w) * input_channels + c_in];
                }
            }
        }
    }
    output[(h_out * out_w + w_out) * output_channels + c_out] = val;
}
"""

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), dilation: tuple = (1, 1), groups: int = 1, bias: bool = False):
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
        input = x
        input_channels = self.in_channels
        output_channels = self.out_channels
        kernel_h, kernel_w = self.kernel_size
        stride_h, stride_w = self.stride
        padding_h, padding_w = self.padding
        dilation_h, dilation_w = self.dilation
        groups = self.groups

        height, width = input.shape[2], input.shape[3]
        out_h = (height + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) // stride_h + 1
        out_w = (width + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) // stride_w + 1

        output = torch.empty((input.size(0), output_channels, out_h, out_w), dtype=input.dtype, device=input.device)

        # Launch CUDA kernel
        conv2d_kernel = load_inline(
            name="conv2d_kernel",
            cpp_sources=cpp_sources,
            cuda_sources=[],
            functions=["conv2d_kernel"],
            verbose=False
        )

        conv2d_kernel(
            input, output,
            input_channels, output_channels,
            kernel_h, kernel_w,
            stride_h, stride_w,
            padding_h, padding_w,
            dilation_h, dilation_w,
            groups,
            width, height, out_h, out_w
        )

        if self.bias:
            output += self.bias.view(1, -1, 1, 1)

        return output