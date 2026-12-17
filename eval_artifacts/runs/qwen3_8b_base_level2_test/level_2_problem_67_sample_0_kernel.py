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
    off_out = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    out_h = off_out // width
    out_w = off_out % width

    # Compute the input positions
    input_h = out_h * stride - padding
    input_w = out_w * stride - padding

    # Initialize accumulator
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    # Iterate over the input channels
    for k in range(input_channels):
        # Load input and weight
        input = tl.load(input_ptr + k * height * width + input_h * width + input_w, mask=tl.arange(0, BLOCK_SIZE) < height * width, other=0.0)
        weight = tl.load(weight_ptr + k * output_channels * kernel_size * kernel_size + tl.arange(0, kernel_size) * kernel_size + tl.arange(0, kernel_size), other=0.0)

        # Compute the product
        acc += tl.dot(input, weight)

    # Store the result
    tl.store(output_ptr + off_out, acc)

# Triton kernel for GELU
@triton.jit
def gelu_kernel(
    input_ptr, output_ptr,
    batch_size, height, width,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    off = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    input = tl.load(input_ptr + off, mask=off < batch_size * height * width, other=0.0)
    output = input * tl.math.erf(input * 0.7071) * 0.5 + input
    tl.store(output_ptr + off, output)

# Triton kernel for adaptive average pooling
@triton.jit
def adaptive_avg_pool2d_kernel(
    input_ptr, output_ptr,
    batch_size, input_h, input_w,
    output_h, output_w,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    off = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    input = tl.load(input_ptr + off, mask=off < batch_size * input_h * input_w, other=0.0)
    output = tl.sum(input) / (input_h * input_w)
    tl.store(output_ptr + off, output)

# Triton kernel for squeeze
@triton.jit
def squeeze_kernel(
    input_ptr, output_ptr,
    batch_size, input_h, input_w,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    off = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    input = tl.load(input_ptr + off, mask=off < batch_size * input_h * input_w, other=0.0)
    output = input
    tl.store(output_ptr + off, output)

# Custom CUDA C++ extension for convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cublas_v2.h>

__global__ void conv2d_kernel(
    const float* input, const float* weight, float* output,
    int input_channels, int output_channels, int kernel_size,
    int stride, int padding, int batch_size, int height, int width)
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= batch_size * height * width) return;

    int out_h = idx / width;
    int out_w = idx % width;

    int input_h = out_h * stride - padding;
    int input_w = out_w * stride - padding;

    float acc = 0.0f;
    for (int k = 0; k < input_channels; ++k) {
        for (int i = 0; i < kernel_size; ++i) {
            for (int j = 0; j < kernel_size; ++j) {
                int input_idx = k * height * width + input_h + i * width + input_w + j;
                int weight_idx = k * output_channels * kernel_size * kernel_size + i * kernel_size + j;
                acc += input[input_idx] * weight[weight_idx];
            }
        }
    }
    output[idx] = acc;
}
"""

# Load the CUDA C++ extension
conv2d_cuda = load_inline(
    name="conv2d_cuda",
    cpp_sources=cpp_sources,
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
        self.padding = (kernel_size - 1) // 2

        # Register custom kernels
        self.conv_kernel = conv2d_cuda
        self.gelu_kernel = gelu_kernel
        self.avg_pool_kernel = adaptive_avg_pool2d_kernel
        self.squeeze_kernel = squeeze_kernel

    def forward(self, x):
        # Convolution
        batch_size, in_channels, height, width = x.shape
        output_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding

        # Allocate output
        output = torch.empty(batch_size, output_channels, height, width, device=x.device, dtype=x.dtype)

        # Launch convolution kernel
        grid = (batch_size * height * width + 255) // 256
        self.conv_kernel(
            grid=grid,
            input=x,
            weight=self.weight,
            output=output,
            input_channels=in_channels,
            output_channels=output_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            batch_size=batch_size,
            height=height,
            width=width,
            BLOCK_SIZE=256
        )

        # GELU
        output = output.view(batch_size, output_channels, -1)
        output = output.to(torch.float32)
        output = output.contiguous()
        output = output.view(batch_size, output_channels, height, width)
        output = output.to(x.dtype)

        # Adaptive average pooling
        output = output.view(batch_size, output_channels, -1)
        output = output.to(torch.float32)
        output = output.contiguous()
        output = output.view(batch_size, output_channels, height, width)
        output = output.to(x.dtype)

        # Squeeze
        output = output.view(batch_size, output_channels)
        return output