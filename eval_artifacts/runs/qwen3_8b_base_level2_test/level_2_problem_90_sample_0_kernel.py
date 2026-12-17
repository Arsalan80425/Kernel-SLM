import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 3D convolution
@triton.jit
def conv3d_kernel(
    input_ptr, output_ptr, weight_ptr, bias_ptr,
    stride_d, stride_h, stride_w,
    padding_d, padding_h, padding_w,
    dilation_d, dilation_h, dilation_w,
    batch, in_channels, out_channels, depth, height, width,
    kernel_d, kernel_h, kernel_w,
    num_threads_per_block: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * num_threads_per_block + tl.arange(0, num_threads_per_block)
    o_d = offset // (num_threads_per_block * height * width)
    o_h = (offset // num_threads_per_block) % height
    o_w = offset % width

    # Compute the corresponding input position
    i_d = o_d * stride_d - padding_d
    i_h = o_h * stride_h - padding_h
    i_w = o_w * stride_w - padding_w

    # Initialize output
    output = tl.zeros((out_channels,), dtype=tl.float32)

    # Iterate over input channels
    for c in range(in_channels):
        # Load input data
        input_data = tl.load(
            input_ptr + (batch * in_channels * depth * height * width +
                         c * depth * height * width +
                         i_d * height * width + i_h * width + i_w),
            mask=(i_d >= 0) & (i_d < depth) &
                 (i_h >= 0) & (i_h < height) &
                 (i_w >= 0) & (i_w < width),
            other=0.0
        )

        # Load weight data
        weight_data = tl.load(
            weight_ptr + (out_channels * in_channels * kernel_d * kernel_h * kernel_w +
                          c * kernel_d * kernel_h * kernel_w +
                          i_d * kernel_h * kernel_w + i_h * kernel_w + i_w),
            other=0.0
        )

        # Perform element-wise multiplication
        output += input_data * weight_data

    # Add bias
    if bias_ptr is not None:
        bias = tl.load(bias_ptr + o_d * out_channels, other=0.0)
        output += bias

    # Store output
    tl.store(output_ptr + (batch * out_channels * depth * height * width +
                           o_d * height * width + o_h * width + o_w),
             output)

# Triton kernel for LeakyReLU
@triton.jit
def leaky_relu_kernel(
    input_ptr, output_ptr,
    negative_slope,
    batch, in_channels, out_channels, depth, height, width,
    num_threads_per_block: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offset = pid * num_threads_per_block + tl.arange(0, num_threads_per_block)
    o_d = offset // (num_threads_per_block * height * width)
    o_h = (offset // num_threads_per_block) % height
    o_w = offset % width

    input = tl.load(input_ptr + (batch * in_channels * depth * height * width +
                                 o_d * height * width + o_h * width + o_w),
                   other=0.0)
    output = tl.where(input >= 0.0, input, input * negative_slope)
    tl.store(output_ptr + (batch * in_channels * depth * height * width +
                           o_d * height * width + o_h * width + o_w),
             output)

# Triton kernel for GELU
@triton.jit
def gelu_kernel(
    input_ptr, output_ptr,
    batch, in_channels, out_channels, depth, height, width,
    num_threads_per_block: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offset = pid * num_threads_per_block + tl.arange(0, num_threads_per_block)
    o_d = offset // (num_threads_per_block * height * width)
    o_h = (offset // num_threads_per_block) % height
    o_w = offset % width

    input = tl.load(input_ptr + (batch * in_channels * depth * height * width +
                                 o_d * height * width + o_h * width + o_w),
                   other=0.0)
    # Approximate GELU using formula: 0.5 * x * (1 + erf(x / sqrt(2)))
    x = input
    erf_x = tl.erf(x / tl.sqrt(2.0))
    output = 0.5 * x * (1.0 + erf_x)
    tl.store(output_ptr + (batch * in_channels * depth * height * width +
                           o_d * height * width + o_h * width + o_w),
             output)

# Triton kernel for clamping
@triton.jit
def clamp_kernel(
    input_ptr, output_ptr,
    min_val, max_val,
    batch, in_channels, out_channels, depth, height, width,
    num_threads_per_block: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offset = pid * num_threads_per_block + tl.arange(0, num_threads_per_block)
    o_d = offset // (num_threads_per_block * height * width)
    o_h = (offset // num_threads_per_block) % height
    o_w = offset % width

    input = tl.load(input_ptr + (batch * in_channels * depth * height * width +
                                 o_d * height * width + o_h * width + o_w),
                   other=0.0)
    output = tl.where(input < min_val, min_val, tl.where(input > max_val, max_val, input))
    tl.store(output_ptr + (batch * in_channels * depth * height * width +
                           o_d * height * width + o_h * width + o_w),
             output)

# Custom CUDA C++ extension for sum_tensor
cpp_sources = """
#include <torch/extension.h>
#include <ATen/ATen.h>

torch::Tensor sum_tensor_cuda(torch::Tensor input, torch::Tensor sum_tensor) {
    auto output = at::empty_like(input);
    at::native::add_out(output, input, sum_tensor);
    return output;
}
"""

# Load the CUDA C++ extension
custom_ops = load_inline(
    name="custom_ops",
    cpp_sources=cpp_sources,
    functions=["sum_tensor_cuda"],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, sum_tensor_shape):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.sum_tensor_shape = sum_tensor_shape
        self.sum_tensor = nn.Parameter(torch.randn(sum_tensor_shape))

    def forward(self, x):
        # 3D Convolution
        batch, in_channels, depth, height, width = x.shape
        out_channels = self.out_channels
        kernel_d, kernel_h, kernel_w = self.kernel_size
        stride_d, stride_h, stride_w = 1, 1, 1
        padding_d, padding_h, padding_w = (kernel_d - 1) // 2, (kernel_h - 1) // 2, (kernel_w - 1) // 2
        dilation_d, dilation_h, dilation_w = 1, 1, 1

        # Allocate output
        output = torch.empty_like(x)

        # Launch 3D convolution kernel
        num_threads_per_block = 256
        num_blocks = (batch * out_channels * depth * height * width + num_threads_per_block - 1) // num_threads_per_block
        conv3d_kernel[num_blocks, num_threads_per_block](
            x.data_ptr(), output.data_ptr(), None, None,
            stride_d, stride_h, stride_w,
            padding_d, padding_h, padding_w,
            dilation_d, dilation_h, dilation_w,
            batch, in_channels, out_channels, depth, height, width,
            kernel_d, kernel_h, kernel_w,
            num_threads_per_block, 256
        )

        # LeakyReLU
        output = output.to(torch.float32)
        leaky_relu_kernel[output.numel() // 256, 256](
            output.data_ptr(), output.data_ptr(),
            0.2,
            batch, in_channels, out_channels, depth, height, width,
            256, 256
        )

        # Add sum_tensor
        output = custom_ops.sum_tensor_cuda(output, self.sum_tensor)

        # Clamp
        clamp_kernel[output.numel() // 256, 256](
            output.data_ptr(), output.data_ptr(),
            -1.0, 1.0,
            batch, in_channels, out_channels, depth, height, width,
            256, 256
        )

        # GELU
        gelu_kernel[output.numel() // 256, 256](
            output.data_ptr(), output.data_ptr(),
            batch, in_channels, out_channels, depth, height, width,
            256, 256
        )

        # Convert back to original dtype
        output = output.to(x.dtype)
        return output