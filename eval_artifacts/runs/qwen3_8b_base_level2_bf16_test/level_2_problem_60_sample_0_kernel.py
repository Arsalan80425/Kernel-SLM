import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 3D transposed convolution
@triton.jit
def triton_conv_transpose3d_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, kernel_size, stride, padding,
    batch_size, depth, height, width,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    dtype: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    o_idx = offset

    # Compute the input indices
    o_depth = o_idx // (height * width)
    o_height = (o_idx // width) % height
    o_width = o_idx % width

    # Compute the input indices for each output position
    i_depth = o_depth + tl.arange(0, GROUP_SIZE)
    i_height = o_height + tl.arange(0, GROUP_SIZE)
    i_width = o_width + tl.arange(0, GROUP_SIZE)

    # Compute the input indices for each channel
    i_channels = tl.arange(0, in_channels)
    o_channels = tl.arange(0, out_channels)

    # Compute the input indices for each group
    group_idx = tl.arange(0, GROUP_SIZE)
    group_offsets = tl.arange(0, in_channels, GROUP_SIZE)

    # Compute the input indices for each output channel
    input_indices = (i_depth * height * width + i_height * width + i_width) * in_channels + i_channels
    output_indices = (o_depth * height * width + o_height * width + o_width) * out_channels + o_channels

    # Load input values
    input_vals = tl.load(input_ptr + input_indices, mask=tl.arange(0, GROUP_SIZE) < in_channels, other=0.0)
    output_vals = tl.load(output_ptr + output_indices, mask=tl.arange(0, GROUP_SIZE) < out_channels, other=0.0)

    # Compute the transposed convolution
    for k in range(kernel_size):
        for l in range(kernel_size):
            for m in range(kernel_size):
                i_depth_k = i_depth + k
                i_height_l = i_height + l
                i_width_m = i_width + m
                if i_depth_k < 0 or i_depth_k >= depth or i_height_l < 0 or i_height_l >= height or i_width_m < 0 or i_width_m >= width:
                    continue
                input_vals += tl.load(input_ptr + (i_depth_k * height * width + i_height_l * width + i_width_m) * in_channels + i_channels, other=0.0)
                output_vals += tl.load(output_ptr + (i_depth_k * height * width + i_height_l * width + i_width_m) * out_channels + o_channels, other=0.0)

    # Store output values
    tl.store(output_ptr + output_indices, output_vals)

# Triton kernel for group normalization
@triton.jit
def triton_group_norm_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, groups, eps,
    batch_size, depth, height, width,
    BLOCK_SIZE: tl.constexpr,
    dtype: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    o_idx = offset

    # Compute the input indices
    o_depth = o_idx // (height * width)
    o_height = (o_idx // width) % height
    o_width = o_idx % width

    # Compute the input indices for each output position
    i_depth = o_depth
    i_height = o_height
    i_width = o_width

    # Compute the input indices for each channel
    i_channels = tl.arange(0, in_channels)
    o_channels = tl.arange(0, out_channels)

    # Compute the input indices for each group
    group_idx = tl.arange(0, groups)
    group_offsets = tl.arange(0, in_channels, groups)

    # Compute the input indices for each output channel
    input_indices = (i_depth * height * width + i_height * width + i_width) * in_channels + i_channels
    output_indices = (o_depth * height * width + o_height * width + o_width) * out_channels + o_channels

    # Load input values
    input_vals = tl.load(input_ptr + input_indices, mask=tl.arange(0, groups) < groups, other=0.0)
    output_vals = tl.load(output_ptr + output_indices, mask=tl.arange(0, groups) < groups, other=0.0)

    # Compute the mean and variance
    mean = tl.sum(input_vals) / groups
    var = tl.sum((input_vals - mean) ** 2) / groups

    # Normalize
    normalized_vals = (input_vals - mean) / tl.sqrt(var + eps)

    # Store output values
    tl.store(output_ptr + output_indices, normalized_vals)

# Triton kernel for Swish activation
@triton.jit
def triton_swish_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels,
    batch_size, depth, height, width,
    BLOCK_SIZE: tl.constexpr,
    dtype: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    o_idx = offset

    # Compute the input indices
    o_depth = o_idx // (height * width)
    o_height = (o_idx // width) % height
    o_width = o_idx % width

    # Compute the input indices for each output position
    i_depth = o_depth
    i_height = o_height
    i_width = o_width

    # Compute the input indices for each channel
    i_channels = tl.arange(0, in_channels)
    o_channels = tl.arange(0, out_channels)

    # Compute the input indices for each output channel
    input_indices = (i_depth * height * width + i_height * width + i_width) * in_channels + i_channels
    output_indices = (o_depth * height * width + o_height * width + o_width) * out_channels + o_channels

    # Load input values
    input_vals = tl.load(input_ptr + input_indices, mask=tl.arange(0, in_channels) < in_channels, other=0.0)
    output_vals = tl.load(output_ptr + output_indices, mask=tl.arange(0, out_channels) < out_channels, other=0.0)

    # Compute Swish activation
    swish_vals = input_vals * torch.sigmoid(input_vals)

    # Store output values
    tl.store(output_ptr + output_indices, swish_vals)

# Triton kernel for HardSwish activation
@triton.jit
def triton_hardswish_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels,
    batch_size, depth, height, width,
    BLOCK_SIZE: tl.constexpr,
    dtype: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    o_idx = offset

    # Compute the input indices
    o_depth = o_idx // (height * width)
    o_height = (o_idx // width) % height
    o_width = o_idx % width

    # Compute the input indices for each output position
    i_depth = o_depth
    i_height = o_height
    i_width = o_width

    # Compute the input indices for each channel
    i_channels = tl.arange(0, in_channels)
    o_channels = tl.arange(0, out_channels)

    # Compute the input indices for each output channel
    input_indices = (i_depth * height * width + i_height * width + i_width) * in_channels + i_channels
    output_indices = (o_depth * height * width + o_height * width + o_width) * out_channels + o_channels

    # Load input values
    input_vals = tl.load(input_ptr + input_indices, mask=tl.arange(0, in_channels) < in_channels, other=0.0)
    output_vals = tl.load(output_ptr + output_indices, mask=tl.arange(0, out_channels) < out_channels, other=0.0)

    # Compute HardSwish activation
    hardswish_vals = input_vals * (input_vals + 3) / 6

    # Store output values
    tl.store(output_ptr + output_indices, hardswish_vals)

# Custom CUDA C++ extension for 3D transposed convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <cmath>

__global__ void conv_transpose3d_kernel(
    const float* input,
    float* output,
    int in_channels, int out_channels, int kernel_size, int stride, int padding,
    int batch_size, int depth, int height, int width
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= batch_size * depth * height * width * out_channels) return;

    int o_depth = idx / (height * width * out_channels);
    int o_height = (idx / (width * out_channels)) % height;
    int o_width = (idx / out_channels) % width;
    int o_channel = idx % out_channels;

    float val = 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
        for (int l = 0; l < kernel_size; ++l) {
            for (int m = 0; m < kernel_size; ++m) {
                int i_depth = o_depth + k;
                int i_height = o_height + l;
                int i_width = o_width + m;
                if (i_depth < 0 || i_depth >= depth || i_height < 0 || i_height >= height || i_width < 0 || i_width >= width) continue;
                int i_channel = 0;
                for (int c = 0; c < in_channels; ++c) {
                    int input_idx = (i_depth * height * width + i_height * width + i_width) * in_channels + c;
                    int output_idx = (o_depth * height * width + o_height * width + o_width) * out_channels + o_channel;
                    val += input[input_idx];
                }
            }
        }
    }
    output[idx] = val;
}
"""

# Custom CUDA C++ extension for group normalization
cpp_sources += """
__global__ void group_norm_kernel(
    const float* input,
    float* output,
    int in_channels, int out_channels, int groups, float eps,
    int batch_size, int depth, int height, int width
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= batch_size * depth * height * width * out_channels) return;

    int o_depth = idx / (height * width * out_channels);
    int o_height = (idx / (width * out_channels)) % height;
    int o_width = (idx / out_channels) % width;
    int o_channel = idx % out_channels;

    float val = 0.0f;
    for (int g = 0; g < groups; ++g) {
        int i_depth = o_depth;
        int i_height = o_height;
        int i_width = o_width;
        int i_channel = g * (in_channels / groups) + (idx % (in_channels / groups));
        int input_idx = (i_depth * height * width + i_height * width + i_width) * in_channels + i_channel;
        val += input[input_idx];
    }
    float mean = val / groups;
    float var = 0.0f;
    for (int g = 0; g < groups; ++g) {
        int i_depth = o_depth;
        int i_height = o_height;
        int i_width = o_width;
        int i_channel = g * (in_channels / groups) + (idx % (in_channels / groups));
        int input_idx = (i_depth * height * width + i_height * width + i_width) * in_channels + i_channel;
        var += (input[input_idx] - mean) * (input[input_idx] - mean);
    }
    var /= groups;
    output[idx] = (input[idx] - mean) / sqrt(var + eps);
}
"""

# Custom CUDA C++ extension for Swish activation
cpp_sources += """
__global__ void swish_kernel(
    const float* input,
    float* output,
    int in_channels, int out_channels,
    int batch_size, int depth, int height, int width
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= batch_size * depth * height * width * out_channels) return;

    float val = input[idx];
    output[idx] = val * (1.0f / (1.0f + exp(-val)));
}
"""

# Custom CUDA C++ extension for HardSwish activation
cpp_sources += """
__global__ void hardswish_kernel(
    const float* input,
    float* output,
    int in_channels, int out_channels,
    int batch_size, int depth, int height, int width
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= batch_size * depth * height * width * out_channels) return;

    float val = input[idx];
    output[idx] = val * (val + 3.0f) / 6.0f;
}
"""

# Load the CUDA C++ extensions
conv_transpose3d = load_inline(
    name="conv_transpose3d",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["conv_transpose3d_kernel"],
    verbose=False
)

group_norm = load_inline(
    name="group_norm",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["group_norm_kernel"],
    verbose=False
)

swish = load_inline(
    name="swish",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["swish_kernel"],
    verbose=False
)

hardswish = load_inline(
    name="hardswish",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["hardswish_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, groups, eps, bias=True):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.groups = groups
        self.eps = eps
        self.bias = bias

    def forward(self, x):
        # Transposed Convolution
        batch_size, in_channels, depth, height, width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding

        # Allocate output
        output = torch.empty_like(x)

        # Launch kernel
        grid = (batch_size * depth * height * width * out_channels + 255) // 256
        conv_transpose3d(
            input=x,
            output=output,
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            batch_size=batch_size,
            depth=depth,
            height=height,
            width=width,
            grid=grid,
            block=(256, 1, 1)
        )

        # Swish activation
        swish(
            input=output,
            output=output,
            in_channels=in_channels,
            out_channels=out_channels,
            batch_size=batch_size,
            depth=depth,
            height=height,
            width=width,
            grid=(batch_size * depth * height * width * out_channels + 255) // 256,
            block=(256, 1, 1)
        )

        # Group Normalization
        group_norm(
            input=output,
            output=output,
            in_channels=in_channels,
            out_channels=out_channels,
            groups=self.groups,
            eps=self.eps,
            batch_size=batch_size,
            depth=depth,
            height=height,
            width=width,
            grid=(batch_size * depth * height * width * out_channels + 255) // 256,
            block=(256, 1, 1)
        )

        # HardSwish activation
        hardswish(
            input=output,
            output=output,
            in_channels=in_channels,
            out_channels=out_channels,
            batch_size=batch_size,
            depth=depth,
            height=height,
            width=width,
            grid=(batch_size * depth * height * width * out_channels + 255) // 256,
            block=(256, 1, 1)
        )

        return output