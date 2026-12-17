import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for transposed convolution
@triton.jit
def transposed_conv_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, kernel_size, stride, padding, output_padding,
    batch_size, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    o_idx = offset // (out_channels * height * width)
    o_channel = (offset // (height * width)) % out_channels
    o_h = (offset // width) % height
    o_w = offset % width

    # Compute the corresponding input indices
    i_h = o_h * stride - output_padding
    i_w = o_w * stride - output_padding
    i_h = tl.maximum(i_h, padding)
    i_w = tl.maximum(i_w, padding)
    i_h = tl.minimum(i_h, height - 1)
    i_w = tl.minimum(i_w, width - 1)

    # Compute the input offset
    i_idx = o_idx * out_channels + o_channel
    i_idx = i_idx * (height + 2 * padding) * (width + 2 * padding) + i_h * (width + 2 * padding) + i_w
    i_idx = i_idx * in_channels + tl.arange(0, BLOCK_SIZE)

    # Load input and compute output
    input_vals = tl.load(input_ptr + i_idx, mask=offset < batch_size * in_channels * (height + 2 * padding) * (width + 2 * padding))
    output_vals = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for k in range(kernel_size):
        for l in range(kernel_size):
            i_h_k = i_h + k
            i_w_l = i_w + l
            i_idx_kl = i_idx + k * (width + 2 * padding) + l
            input_vals_kl = tl.load(input_ptr + i_idx_kl, mask=offset < batch_size * in_channels * (height + 2 * padding) * (width + 2 * padding))
            output_vals += input_vals_kl
    tl.store(output_ptr + offset, output_vals)

# Triton kernel for bias addition
@triton.jit
def bias_add_kernel(
    input_ptr, output_ptr,
    bias_ptr,
    in_channels, out_channels, kernel_size, stride, padding, output_padding,
    batch_size, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    o_idx = offset // (out_channels * height * width)
    o_channel = (offset // (height * width)) % out_channels
    o_h = (offset // width) % height
    o_w = offset % width

    # Compute the corresponding input indices
    i_h = o_h * stride - output_padding
    i_w = o_w * stride - output_padding
    i_h = tl.maximum(i_h, padding)
    i_w = tl.maximum(i_w, padding)
    i_h = tl.minimum(i_h, height - 1)
    i_w = tl.minimum(i_w, width - 1)

    # Compute the input offset
    i_idx = o_idx * out_channels + o_channel
    i_idx = i_idx * (height + 2 * padding) * (width + 2 * padding) + i_h * (width + 2 * padding) + i_w
    i_idx = i_idx * in_channels + tl.arange(0, BLOCK_SIZE)

    # Load input and bias
    input_vals = tl.load(input_ptr + i_idx, mask=offset < batch_size * in_channels * (height + 2 * padding) * (width + 2 * padding))
    bias_vals = tl.load(bias_ptr + o_channel * height * width + tl.arange(0, BLOCK_SIZE), mask=offset < batch_size * out_channels * height * width)

    # Add bias
    output_vals = input_vals + bias_vals
    tl.store(output_ptr + offset, output_vals)

# Triton kernel for clamp
@triton.jit
def clamp_kernel(
    input_ptr, output_ptr,
    min_val, max_val,
    batch_size, height, width,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    o_idx = offset // (height * width)
    o_h = (offset // width) % height
    o_w = offset % width

    input_vals = tl.load(input_ptr + offset, mask=offset < batch_size * height * width)
    output_vals = tl.where(input_vals < min_val, min_val, input_vals)
    output_vals = tl.where(output_vals > max_val, max_val, output_vals)
    tl.store(output_ptr + offset, output_vals)

# Triton kernel for scaling
@triton.jit
def scale_kernel(
    input_ptr, output_ptr,
    scaling_factor,
    batch_size, height, width,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    input_vals = tl.load(input_ptr + offset, mask=offset < batch_size * height * width)
    output_vals = input_vals * scaling_factor
    tl.store(output_ptr + offset, output_vals)

# Triton kernel for division
@triton.jit
def divide_kernel(
    input_ptr, output_ptr,
    scaling_factor,
    batch_size, height, width,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    input_vals = tl.load(input_ptr + offset, mask=offset < batch_size * height * width)
    output_vals = input_vals / scaling_factor
    tl.store(output_ptr + offset, output_vals)

# Custom CUDA C++ extension for transposed convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <cmath>

__global__ void transposed_conv_kernel(
    const float* input, float* output,
    int in_channels, int out_channels, int kernel_size, int stride, int padding, int output_padding,
    int batch_size, int height, int width
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int batch = idx / (out_channels * height * width);
    int o_channel = (idx / (height * width)) % out_channels;
    int o_h = (idx / width) % height;
    int o_w = idx % width;

    int i_h = o_h * stride - output_padding;
    int i_w = o_w * stride - output_padding;
    i_h = std::max(i_h, padding);
    i_w = std::max(i_w, padding);
    i_h = std::min(i_h, height - 1);
    i_w = std::min(i_w, width - 1);

    int i_idx = o_channel * (height + 2 * padding) * (width + 2 * padding) + i_h * (width + 2 * padding) + i_w;
    i_idx = batch * in_channels * (height + 2 * padding) * (width + 2 * padding) + i_idx;

    float val = 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
        for (int l = 0; l < kernel_size; ++l) {
            int i_h_k = i_h + k;
            int i_w_l = i_w + l;
            int i_idx_kl = i_idx + k * (width + 2 * padding) + l;
            val += input[i_idx_kl];
        }
    }
    output[idx] = val;
}
"""

# Load the CUDA C++ extension
cpp_extension = load_inline(
    name="custom_ops",
    cpp_sources=cpp_sources,
    cuda_sources=[],
    functions=["transposed_conv_kernel"],
    extra_cflags=["-std=c++17"],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape, scaling_factor):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.bias_shape = bias_shape
        self.scaling_factor = scaling_factor

    def forward(self, x):
        # Transposed convolution
        batch_size, in_channels, height, width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding
        output_padding = self.output_padding
        output_height = (height - 1) * stride + output_padding
        output_width = (width - 1) * stride + output_padding

        output = torch.empty((batch_size, out_channels, output_height, output_width), dtype=x.dtype, device=x.device)
        grid = (output.numel() + 1023) // 1024
        transposed_conv_kernel[grid, 1024](x, output, self.in_channels, self.out_channels, self.kernel_size, self.stride, self.padding, self.output_padding, batch_size, height, width)

        # Bias addition
        bias = torch.nn.Parameter(torch.randn(self.bias_shape, dtype=x.dtype, device=x.device))
        output = output + bias

        # Clamp
        output = torch.clamp(output, min=0.0, max=1.0)

        # Scale
        output = output * self.scaling_factor

        # Clamp again
        output = torch.clamp(output, min=0.0, max=1.0)

        # Divide
        output = output / self.scaling_factor

        return output