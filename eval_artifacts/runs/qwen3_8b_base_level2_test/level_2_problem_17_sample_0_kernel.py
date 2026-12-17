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
    pid = tl.program_id(axis=0)
    off_b = pid * BLOCK_SIZE
    off_b = tl.arange(0, BLOCK_SIZE) + off_b
    off_b = tl.reshape(off_b, (BLOCK_SIZE,))

    # Compute the position in the input
    off_h = tl.arange(0, BLOCK_SIZE)
    off_w = tl.arange(0, BLOCK_SIZE)
    off_c = tl.arange(0, output_channels)

    # Compute the offset in the input
    input_offset = off_b[:, None, None, None] * input_channels * height * width
    input_offset += off_c[None, :, None, None] * height * width
    input_offset += off_h[None, None, :, None] * width
    input_offset += off_w[None, None, None, :]

    # Load input
    input_vals = tl.load(input_ptr + input_offset, mask=off_b < batch_size, other=0.0)

    # Compute the weight offset
    weight_offset = off_c[:, None, None, None] * kernel_size * kernel_size
    weight_offset += off_h[None, :, None, None] * kernel_size
    weight_offset += off_w[None, None, :, None]

    # Load weights
    weight_vals = tl.load(weight_ptr + weight_offset, other=0.0)

    # Compute the output
    output_vals = tl.sum(input_vals * weight_vals, axis=(1, 2, 3))
    output_vals = output_vals / tl.sum(weight_vals, axis=(1, 2, 3))

    # Store output
    output_offset = off_b[:, None, None, None] * output_channels * height * width
    output_offset += off_c[None, :, None, None] * height * width
    output_offset += off_h[None, None, :, None] * width
    output_offset += off_w[None, None, None, :]

    tl.store(output_ptr + output_offset, output_vals)

# Triton kernel for instance normalization
@triton.jit
def instance_norm_kernel(
    input_ptr, output_ptr,
    input_channels, height, width,
    eps: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(axis=0)
    off_b = pid * BLOCK_SIZE
    off_b = tl.arange(0, BLOCK_SIZE) + off_b
    off_b = tl.reshape(off_b, (BLOCK_SIZE,))

    # Compute the position in the input
    off_c = tl.arange(0, BLOCK_SIZE)
    off_h = tl.arange(0, BLOCK_SIZE)
    off_w = tl.arange(0, BLOCK_SIZE)

    # Compute the offset in the input
    input_offset = off_b[:, None, None, None] * input_channels * height * width
    input_offset += off_c[None, :, None, None] * height * width
    input_offset += off_h[None, None, :, None] * width
    input_offset += off_w[None, None, None, :]

    # Load input
    input_vals = tl.load(input_ptr + input_offset, mask=off_b < batch_size, other=0.0)

    # Compute mean and variance
    mean = tl.sum(input_vals, axis=(1, 2, 3)) / (input_channels * height * width)
    var = tl.sum((input_vals - mean) ** 2, axis=(1, 2, 3)) / (input_channels * height * width)

    # Normalize
    output_vals = (input_vals - mean) / tl.sqrt(var + eps)

    # Store output
    output_offset = off_b[:, None, None, None] * input_channels * height * width
    output_offset += off_c[None, :, None, None] * height * width
    output_offset += off_h[None, None, :, None] * width
    output_offset += off_w[None, None, None, :]

    tl.store(output_ptr + output_offset, output_vals)

# Custom CUDA C++ extension for convolution and instance normalization
cpp_sources = """
#include <cuda_runtime.h>
#include <cublas_v2.h>

__global__ void conv2d_kernel(
    const float* input, const float* weight, float* output,
    int input_channels, int output_channels, int kernel_size,
    int stride, int padding, int batch_size, int height, int width)
{
    int b = blockIdx.x;
    int c = threadIdx.x;
    int h = threadIdx.y;
    int w = threadIdx.z;

    int input_offset = b * input_channels * height * width;
    input_offset += c * height * width;
    input_offset += h * width;
    input_offset += w;

    float val = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int input_h = h + kh - padding;
            int input_w = w + kw - padding;
            if (input_h >= 0 && input_h < height && input_w >= 0 && input_w < width) {
                int weight_offset = c * kernel_size * kernel_size;
                weight_offset += kh * kernel_size;
                weight_offset += kw;
                val += input[input_offset] * weight[weight_offset];
            }
        }
    }
    output[b * output_channels * height * width + c * height * width + h * width + w] = val;
}

__global__ void instance_norm_kernel(
    const float* input, float* output,
    int input_channels, int height, int width,
    float eps)
{
    int b = blockIdx.x;
    int c = threadIdx.x;
    int h = threadIdx.y;
    int w = threadIdx.z;

    float mean = 0.0f;
    float var = 0.0f;
    for (int i = 0; i < height; ++i) {
        for (int j = 0; j < width; ++j) {
            int input_offset = b * input_channels * height * width;
            input_offset += c * height * width;
            input_offset += i * width;
            input_offset += j;
            float val = input[input_offset];
            mean += val;
            var += val * val;
        }
    }
    mean /= (height * width);
    var /= (height * width);
    var -= mean * mean;
    var = max(var, 1e-5f);

    float norm = (input[b * input_channels * height * width + c * height * width + h * width + w] - mean) / sqrt(var + eps);
    output[b * input_channels * height * width + c * height * width + h * width + w] = norm;
}
"""

cuda_sources = """
#include <cuda_runtime.h>
#include <cublas_v2.h>

extern "C" {
    __global__ void conv2d_kernel(
        const float* input, const float* weight, float* output,
        int input_channels, int output_channels, int kernel_size,
        int stride, int padding, int batch_size, int height, int width);
    __global__ void instance_norm_kernel(
        const float* input, float* output,
        int input_channels, int height, int width,
        float eps);
}
"""

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, divide_by):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.divide_by = divide_by

        # Load Triton kernels
        self.conv_kernel = conv2d_kernel
        self.norm_kernel = instance_norm_kernel

        # Load CUDA C++ kernels
        self.conv_kernel_cuda = load_inline(
            name="conv2d_cuda",
            cpp_sources=cpp_sources,
            cuda_sources=cuda_sources,
            functions=["conv2d_kernel", "instance_norm_kernel"],
            verbose=False
        )

    def forward(self, x):
        # Custom convolution
        input_channels = self.in_channels
        output_channels = self.out_channels
        kernel_size = self.kernel_size
        batch_size = x.shape[0]
        height = x.shape[2]
        width = x.shape[3]

        # Allocate output
        output = torch.empty_like(x)

        # Launch convolution kernel
        grid = (batch_size,)
        self.conv_kernel_cuda(
            input=x, weight=None, output=output,
            input_channels=input_channels, output_channels=output_channels,
            kernel_size=kernel_size, stride=1, padding=1,
            batch_size=batch_size, height=height, width=width,
            grid=grid
        )

        # Instance normalization
        eps = 1e-5
        self.norm_kernel(
            input=output, output=output,
            input_channels=output_channels, height=height, width=width,
            eps=eps
        )

        # Divide by constant
        output /= self.divide_by

        return output