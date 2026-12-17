import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 3D convolution
@triton.jit
def conv3d_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, kernel_size,
    stride, dilation, padding,
    batch_size, depth, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    o_depth = offset // (height * width)
    o_height = (offset // width) % height
    o_width = offset % width

    # Compute the input indices
    input_offset = o_depth * height * width * in_channels + o_height * width * in_channels + o_width * in_channels
    input_offset = input_offset + tl.arange(0, BLOCK_SIZE) * (height * width * in_channels)

    # Load input values
    input_vals = tl.load(input_ptr + input_offset, mask=offset < batch_size * depth * height * width * in_channels, other=0.0)

    # Compute the output values
    output_vals = tl.sum(input_vals, axis=1)

    # Store output values
    output_offset = o_depth * height * width * out_channels + o_height * width * out_channels + o_width * out_channels
    output_offset = output_offset + tl.arange(0, BLOCK_SIZE) * (height * width * out_channels)
    tl.store(output_ptr + output_offset, output_vals)

# Triton kernel for softmax
@triton.jit
def softmax_kernel(
    input_ptr, output_ptr,
    batch_size, depth, height, width,
    out_channels,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    o_depth = offset // (height * width)
    o_height = (offset // width) % height
    o_width = offset % width

    # Compute the input indices
    input_offset = o_depth * height * width * out_channels + o_height * width * out_channels + o_width * out_channels
    input_offset = input_offset + tl.arange(0, BLOCK_SIZE) * (height * width * out_channels)

    # Load input values
    input_vals = tl.load(input_ptr + input_offset, mask=offset < batch_size * depth * height * width * out_channels, other=0.0)

    # Compute softmax
    max_val = tl.max(input_vals, axis=1)
    exp_vals = tl.exp(input_vals - max_val)
    sum_exp = tl.sum(exp_vals, axis=1)
    output_vals = exp_vals / sum_exp

    # Store output values
    output_offset = o_depth * height * width * out_channels + o_height * width * out_channels + o_width * out_channels
    output_offset = output_offset + tl.arange(0, BLOCK_SIZE) * (height * width * out_channels)
    tl.store(output_ptr + output_offset, output_vals)

# Triton kernel for max pooling
@triton.jit
def max_pool3d_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, kernel_size,
    stride, padding,
    batch_size, depth, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    o_depth = offset // (height * width)
    o_height = (offset // width) % height
    o_width = offset % width

    # Compute the input indices
    input_offset = o_depth * height * width * in_channels + o_height * width * in_channels + o_width * in_channels
    input_offset = input_offset + tl.arange(0, BLOCK_SIZE) * (height * width * in_channels)

    # Load input values
    input_vals = tl.load(input_ptr + input_offset, mask=offset < batch_size * depth * height * width * in_channels, other=-float('inf'))

    # Compute max value
    max_val = tl.max(input_vals, axis=1)

    # Store output values
    output_offset = o_depth * height * width * out_channels + o_height * width * out_channels + o_width * out_channels
    output_offset = output_offset + tl.arange(0, BLOCK_SIZE) * (height * width * out_channels)
    tl.store(output_ptr + output_offset, max_val)

# Custom CUDA C++ extension for the model
cpp_sources = """
#include <cuda_runtime.h>
#include <cublas_v2.h>

__global__ void conv3d_kernel(
    const float* input, float* output,
    int in_channels, int out_channels, int kernel_size,
    int stride, int dilation, int padding,
    int batch_size, int depth, int height, int width)
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int o_depth = idx / (height * width);
    int o_height = (idx % (height * width)) / width;
    int o_width = idx % width;

    int input_offset = o_depth * height * width * in_channels + o_height * width * in_channels + o_width * in_channels;
    input_offset = input_offset + threadIdx.x * (height * width * in_channels);

    float val = 0.0f;
    for (int i = 0; i < kernel_size; ++i) {
        for (int j = 0; j < kernel_size; ++j) {
            for (int k = 0; k < kernel_size; ++k) {
                int input_idx = input_offset + i * height * width * in_channels + j * width * in_channels + k * in_channels;
                val += input[input_idx];
            }
        }
    }
    output[idx] = val;
}

__global__ void softmax_kernel(
    const float* input, float* output,
    int batch_size, int depth, int height, int width,
    int out_channels)
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int o_depth = idx / (height * width);
    int o_height = (idx % (height * width)) / width;
    int o_width = idx % width;

    int input_offset = o_depth * height * width * out_channels + o_height * width * out_channels + o_width * out_channels;
    input_offset = input_offset + threadIdx.x * (height * width * out_channels);

    float max_val = -1e30f;
    float sum_exp = 0.0f;
    for (int i = 0; i < out_channels; ++i) {
        float val = input[input_offset + i];
        if (val > max_val) max_val = val;
    }

    for (int i = 0; i < out_channels; ++i) {
        float val = input[input_offset + i];
        float exp_val = expf(val - max_val);
        sum_exp += exp_val;
    }

    for (int i = 0; i < out_channels; ++i) {
        float val = input[input_offset + i];
        float exp_val = expf(val - max_val);
        output[input_offset + i] = exp_val / sum_exp;
    }
}

__global__ void max_pool3d_kernel(
    const float* input, float* output,
    int in_channels, int out_channels, int kernel_size,
    int stride, int padding,
    int batch_size, int depth, int height, int width)
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int o_depth = idx / (height * width);
    int o_height = (idx % (height * width)) / width;
    int o_width = idx % width;

    int input_offset = o_depth * height * width * in_channels + o_height * width * in_channels + o_width * in_channels;
    input_offset = input_offset + threadIdx.x * (height * width * in_channels);

    float max_val = -1e30f;
    for (int i = 0; i < kernel_size; ++i) {
        for (int j = 0; j < kernel_size; ++j) {
            for (int k = 0; k < kernel_size; ++k) {
                int input_idx = input_offset + i * height * width * in_channels + j * width * in_channels + k * in_channels;
                if (input[input_idx] > max_val) max_val = input[input_idx];
            }
        }
    }
    output[idx] = max_val;
}
"""

cuda_sources = """
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <math.h>

__global__ void conv3d_kernel(
    const float* input, float* output,
    int in_channels, int out_channels, int kernel_size,
    int stride, int dilation, int padding,
    int batch_size, int depth, int height, int width)
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int o_depth = idx / (height * width);
    int o_height = (idx % (height * width)) / width;
    int o_width = idx % width;

    int input_offset = o_depth * height * width * in_channels + o_height * width * in_channels + o_width * in_channels;
    input_offset = input_offset + threadIdx.x * (height * width * in_channels);

    float val = 0.0f;
    for (int i = 0; i < kernel_size; ++i) {
        for (int j = 0; j < kernel_size; ++j) {
            for (int k = 0; k < kernel_size; ++k) {
                int input_idx = input_offset + i * height * width * in_channels + j * width * in_channels + k * in_channels;
                val += input[input_idx];
            }
        }
    }
    output[idx] = val;
}

__global__ void softmax_kernel(
    const float* input, float* output,
    int batch_size, int depth, int height, int width,
    int out_channels)
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int o_depth = idx / (height * width);
    int o_height = (idx % (height * width)) / width;
    int o_width = idx % width;

    int input_offset = o_depth * height * width * out_channels + o_height * width * out_channels + o_width * out_channels;
    input_offset = input_offset + threadIdx.x * (height * width * out_channels);

    float max_val = -1e30f;
    float sum_exp = 0.0f;
    for (int i = 0; i < out_channels; ++i) {
        float val = input[input_offset + i];
        if (val > max_val) max_val = val;
    }

    for (int i = 0; i < out_channels; ++i) {
        float val = input[input_offset + i];
        float exp_val = expf(val - max_val);
        sum_exp += exp_val;
    }

    for (int i = 0; i < out_channels; ++i) {
        float val = input[input_offset + i];
        float exp_val = expf(val - max_val);
        output[input_offset + i] = exp_val / sum_exp;
    }
}

__global__ void max_pool3d_kernel(
    const float* input, float* output,
    int in_channels, int out_channels, int kernel_size,
    int stride, int padding,
    int batch_size, int depth, int height, int width)
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int o_depth = idx / (height * width);
    int o_height = (idx % (height * width)) / width;
    int o_width = idx % width;

    int input_offset = o_depth * height * width * in_channels + o_height * width * in_channels + o_width * in_channels;
    input_offset = input_offset + threadIdx.x * (height * width * in_channels);

    float max_val = -1e30f;
    for (int i = 0; i < kernel_size; ++i) {
        for (int j = 0; j < kernel_size; ++j) {
            for (int k = 0; k < kernel_size; ++k) {
                int input_idx = input_offset + i * height * width * in_channels + j * width * in_channels + k * in_channels;
                if (input[input_idx] > max_val) max_val = input[input_idx];
            }
        }
    }
    output[idx] = max_val;
}
"""

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, pool_kernel_size):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.pool_kernel_size = pool_kernel_size
        self.stride = 1
        self.dilation = 1
        self.padding = 1

        # Load CUDA C++ extension
        self.conv_kernel = load_inline(
            name="conv3d_kernel",
            cpp_sources=cpp_sources,
            cuda_sources=cuda_sources,
            functions=["conv3d_kernel", "softmax_kernel", "max_pool3d_kernel"],
            verbose=False
        )

    def forward(self, x):
        # Ensure input is in BF16
        x = x.to(torch.bfloat16)

        # Conv3d
        batch_size, in_channels, depth, height, width = x.shape
        out_depth = (depth + 2 * self.padding - self.kernel_size) // self.stride + 1
        out_height = (height + 2 * self.padding - self.kernel_size) // self.stride + 1
        out_width = (width + 2 * self.padding - self.kernel_size) // self.stride + 1

        output = torch.empty(batch_size, self.out_channels, out_depth, out_height, out_width, device=x.device, dtype=torch.float32)
        self.conv_kernel(
            input=x.contiguous().view(-1),
            output=output.contiguous().view(-1),
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_size=self.kernel_size,
            stride=self.stride,
            dilation=self.dilation,
            padding=self.padding,
            batch_size=batch_size,
            depth=depth,
            height=height,
            width=width,
            grid=(output.numel() + 255) // 256
        )

        # Softmax
        output = output.view(batch_size, self.out_channels, out_depth, out_height, out_width)
        output = output.to(torch.float32)
        output = output.contiguous().view(-1)
        output = torch.empty_like(output, dtype=torch.float32)
        self.conv_kernel(
            input=output,
            output=output,
            batch_size=batch_size,
            depth=out_depth,
            height=out_height,
            width=out_width,
            out_channels=self.out_channels,
            grid=(output.numel() + 255) // 256
        )

        # Max Pooling 1
        out_depth = (out_depth + 2 * self.padding - self.pool_kernel_size) // self.stride + 1
        out_height = (out_height + 2 * self.padding - self.pool_kernel_size) // self.stride + 1
        out_width = (out_width + 2 * self.padding - self.pool_kernel_size) // self.stride + 1

        output = output.view(batch_size, self.out_channels, out_depth, out_height, out_width)
        output = output.contiguous().view(-1)
        output = torch.empty_like(output, dtype=torch.float32)
        self.conv_kernel(
            input=output,
            output=output,
            in_channels=self.out_channels,
            out_channels=self.out_channels,
            kernel_size=self.pool_kernel_size,
            stride=self.stride,
            padding=self.padding,
            batch_size=batch_size,
            depth=out_depth,
            height=out_height,
            width=out_width,
            grid=(output.numel() + 255) // 256
        )

        # Max Pooling 2
        out_depth = (out_depth + 2 * self.padding - self.pool_kernel_size) // self.stride + 1
        out_height = (out_height + 2 * self.padding - self.pool_kernel_size) // self.stride + 1
        out_width = (out_width + 2 * self.padding - self.pool_kernel_size) // self.stride + 1

        output = output.view(batch_size, self.out_channels, out_depth, out_height, out_width)
        output = output.contiguous().view(-1)
        output = torch.empty_like(output, dtype=torch.float32)
        self.conv_kernel(
            input=output,
            output=output,
            in_channels=self.out_channels,
            out_channels=self.out_channels,
            kernel_size=self.pool_kernel_size,
            stride=self.stride,
            padding=self.padding,
            batch_size=batch_size,
            depth=out_depth,
            height=out_height,
            width=out_width,
            grid=(output.numel() + 255) // 256
        )

        # Cast back to BF16
        output = output.view(batch_size, self.out_channels, out_depth, out_height, out_width)
        output = output.to(torch.bfloat16)
        return output