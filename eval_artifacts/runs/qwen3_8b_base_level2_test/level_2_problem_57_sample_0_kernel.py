import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 2D convolution
@triton.jit
def conv2d_kernel(
    input_ptr, weight_ptr, output_ptr,
    input_channels, output_channels, kernel_size,
    stride, padding, batch_size, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off_b = pid * BLOCK_SIZE
    off_b = tl.arange(0, BLOCK_SIZE) + off_b
    off_b = tl.where(off_b >= batch_size, 0, off_b)

    # Compute the position in the input
    off_h = tl.arange(0, BLOCK_SIZE)
    off_w = tl.arange(0, BLOCK_SIZE)
    off_c = tl.arange(0, BLOCK_SIZE)
    off_k = tl.arange(0, BLOCK_SIZE)

    # Compute the output index
    output_idx = off_b[:, None, None, None] * (height * width * output_channels) + \
                 off_h[None, :, None, None] * (width * output_channels) + \
                 off_w[None, None, :, None] * output_channels + \
                 off_c[None, None, None, :]

    # Compute the input index
    input_idx = off_b[:, None, None, None] * (height * width * input_channels) + \
                (off_h[None, :, None, None] + padding) * (width * input_channels) + \
                (off_w[None, None, :, None] + padding) * input_channels + \
                off_c[None, None, None, :]

    # Load weights
    weight = tl.load(weight_ptr + off_k[None, None, None, :] + off_c[None, :, None, None] * kernel_size * kernel_size)

    # Compute the convolution
    acc = tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=tl.float32)
    for k in range(kernel_size):
        for i in range(kernel_size):
            input_idx_k = input_idx + (k * width + i) * input_channels
            input_val = tl.load(input_ptr + input_idx_k, mask=off_b < batch_size)
            acc += input_val * weight[k, i]

    # Store the result
    tl.store(output_ptr + output_idx, acc)

# Triton kernel for ReLU
@triton.jit
def relu_kernel(
    input_ptr, output_ptr,
    batch_size, height, width, channels,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    off_b = pid * BLOCK_SIZE
    off_b = tl.arange(0, BLOCK_SIZE) + off_b
    off_b = tl.where(off_b >= batch_size, 0, off_b)

    off_h = tl.arange(0, BLOCK_SIZE)
    off_w = tl.arange(0, BLOCK_SIZE)
    off_c = tl.arange(0, BLOCK_SIZE)

    input_idx = off_b[:, None, None, None] * (height * width * channels) + \
                off_h[None, :, None, None] * (width * channels) + \
                off_w[None, None, :, None] * channels + \
                off_c[None, None, None, :]

    input_val = tl.load(input_ptr + input_idx, mask=off_b < batch_size)
    output_val = tl.maximum(input_val, 0.0)
    tl.store(output_ptr + input_idx, output_val)

# Triton kernel for HardSwish
@triton.jit
def hardswish_kernel(
    input_ptr, output_ptr,
    batch_size, height, width, channels,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    off_b = pid * BLOCK_SIZE
    off_b = tl.arange(0, BLOCK_SIZE) + off_b
    off_b = tl.where(off_b >= batch_size, 0, off_b)

    off_h = tl.arange(0, BLOCK_SIZE)
    off_w = tl.arange(0, BLOCK_SIZE)
    off_c = tl.arange(0, BLOCK_SIZE)

    input_idx = off_b[:, None, None, None] * (height * width * channels) + \
                off_h[None, :, None, None] * (width * channels) + \
                off_w[None, None, :, None] * channels + \
                off_c[None, None, None, :]

    input_val = tl.load(input_ptr + input_idx, mask=off_b < batch_size)
    output_val = input_val * tl.clamp((input_val + 3) / 6, 0, 1)
    tl.store(output_ptr + input_idx, output_val)

# Custom CUDA C++ extension for convolution
cpp_sources = """
#include <torch/extension.h>
#include <ATen/ATen.h>

__global__ void conv2d_kernel(
    const float* input, const float* weight, float* output,
    int input_channels, int output_channels, int kernel_size,
    int stride, int padding, int batch_size, int height, int width
) {
    int b = blockIdx.x;
    int c = threadIdx.x;
    int h = threadIdx.y;
    int w = threadIdx.z;

    int output_h = (h + padding) / stride;
    int output_w = (w + padding) / stride;

    float acc = 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
        for (int i = 0; i < kernel_size; ++i) {
            int input_h = h + k;
            int input_w = w + i;
            int input_idx = b * input_channels * height * width + c * height * width + input_h * width + input_w;
            acc += input[input_idx] * weight[k * kernel_size + i];
        }
    }
    output[b * output_channels * height * width + c * height * width + output_h * width + output_w] = acc;
}
"""

cuda_sources = """
#include <torch/extension.h>
#include <ATen/ATen.h>

__global__ void conv2d_kernel(
    const float* input, const float* weight, float* output,
    int input_channels, int output_channels, int kernel_size,
    int stride, int padding, int batch_size, int height, int width
) {
    int b = blockIdx.x;
    int c = threadIdx.x;
    int h = threadIdx.y;
    int w = threadIdx.z;

    int output_h = (h + padding) / stride;
    int output_w = (w + padding) / stride;

    float acc = 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
        for (int i = 0; i < kernel_size; ++i) {
            int input_h = h + k;
            int input_w = w + i;
            int input_idx = b * input_channels * height * width + c * height * width + input_h * width + input_w;
            acc += input[input_idx] * weight[k * kernel_size + i];
        }
    }
    output[b * output_channels * height * width + c * height * width + output_h * width + output_w] = acc;
}
"""

# Load the CUDA C++ extension
conv2d_cuda = load_inline(
    name="conv2d_cuda",
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    functions=["conv2d_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = 1
        self.padding = 1

    def forward(self, x):
        # Custom convolution
        batch_size, in_channels, height, width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding

        # Allocate output
        output = torch.empty((batch_size, out_channels, height, width), dtype=x.dtype, device=x.device)

        # Launch convolution kernel
        grid = (batch_size,)
        block = (out_channels, height, width)
        conv2d_cuda.conv2d_kernel(
            input=x.contiguous().data_ptr(),
            weight=self.weight.data_ptr(),
            output=output.data_ptr(),
            input_channels=in_channels,
            output_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            batch_size=batch_size,
            height=height,
            width=width
        )

        # ReLU
        output = output.to(x.dtype)
        output = output.contiguous()
        grid = (batch_size,)
        block = (out_channels, height, width)
        relu_kernel(
            input_ptr=output.data_ptr(),
            output_ptr=output.data_ptr(),
            batch_size=batch_size,
            height=height,
            width=width,
            channels=out_channels,
            num_warps=4
        )

        # HardSwish
        output = output.to(x.dtype)
        output = output.contiguous()
        grid = (batch_size,)
        block = (out_channels, height, width)
        hardswish_kernel(
            input_ptr=output.data_ptr(),
            output_ptr=output.data_ptr(),
            batch_size=batch_size,
            height=height,
            width=width,
            channels=out_channels,
            num_warps=4
        )

        return output