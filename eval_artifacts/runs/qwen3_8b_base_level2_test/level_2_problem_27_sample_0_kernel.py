import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl

# Triton kernel for 3D convolution
@triton.jit
def triton_conv3d_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, kernel_size,
    stride_d, stride_h, stride_w,
    padding_d, padding_h, padding_w,
    dilation_d, dilation_h, dilation_w,
    batch_size, depth, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the 3D index
    pid = tl.program_id(axis=0)
    d = pid // (height * width)
    h = (pid // width) % height
    w = pid % width

    # Compute the offset in the input
    input_offset = d * height * width * in_channels + h * width * in_channels + w * in_channels
    output_offset = d * height * width * out_channels + h * width * out_channels + w * out_channels

    # Initialize the output
    output = tl.zeros((out_channels,), dtype=tl.float32)

    # Iterate over the input channels
    for c in range(in_channels):
        input_ptr_c = input_ptr + input_offset + c
        for kd in range(kernel_size):
            for kh in range(kernel_size):
                for kw in range(kernel_size):
                    # Compute the input coordinates
                    d_in = d + kd - dilation_d
                    h_in = h + kh - dilation_h
                    w_in = w + kw - dilation_w
                    if d_in < 0 or d_in >= depth or h_in < 0 or h_in >= height or w_in < 0 or w_in >= width:
                        continue
                    input_idx = d_in * height * width + h_in * width + w_in
                    input_val = tl.load(input_ptr + input_idx + c)
                    output += input_val

    # Store the result
    tl.store(output_ptr + output_offset, output)

# Triton kernel for hardswish activation
@triton.jit
def triton_hardswish_kernel(input_ptr, output_ptr, input_size, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    idx = pid
    if idx >= input_size:
        return
    input_val = tl.load(input_ptr + idx)
    output_val = input_val * (input_val + 3) / 6
    tl.store(output_ptr + idx, output_val)

# Triton kernel for group normalization
@triton.jit
def triton_group_norm_kernel(
    input_ptr, gamma_ptr, beta_ptr, output_ptr,
    in_channels, num_groups, group_size,
    batch_size, depth, height, width,
    eps: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    group_id = pid // (depth * height * width)
    d = (pid // (height * width)) % depth
    h = (pid // width) % height
    w = pid % width
    offset = group_id * group_size + d * height * width + h * width + w
    input_val = tl.load(input_ptr + offset)
    gamma = tl.load(gamma_ptr + group_id)
    beta = tl.load(beta_ptr + group_id)
    output_val = input_val * gamma + beta
    tl.store(output_ptr + offset, output_val)

# Triton kernel for mean pooling across spatial dimensions
@triton.jit
def triton_mean_pooling_kernel(
    input_ptr, output_ptr,
    in_channels, batch_size, depth, height, width,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    batch_id = pid // (depth * height * width)
    group_id = (pid // width) % (depth * height)
    offset = batch_id * depth * height * width + group_id * width + pid % width
    input_val = tl.load(input_ptr + offset)
    output_val = input_val / (depth * height * width)
    tl.store(output_ptr + batch_id * in_channels + group_id * width + pid % width, output_val)

# Custom CUDA C++ kernel for 3D convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void conv3d_kernel(
    const float* input,
    float* output,
    int in_channels, int out_channels, int kernel_size,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int dilation_d, int dilation_h, int dilation_w,
    int batch_size, int depth, int height, int width
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int d = pid / (height * width);
    int h = (pid / width) % height;
    int w = pid % width;

    float sum = 0.0f;
    for (int c = 0; c < in_channels; ++c) {
        int input_offset = d * height * width * in_channels + h * width * in_channels + w * in_channels + c;
        for (int kd = 0; kd < kernel_size; ++kd) {
            for (int kh = 0; kh < kernel_size; ++kh) {
                for (int kw = 0; kw < kernel_size; ++kw) {
                    int d_in = d + kd - dilation_d;
                    int h_in = h + kh - dilation_h;
                    int w_in = w + kw - dilation_w;
                    if (d_in < 0 || d_in >= depth || h_in < 0 || h_in >= height || w_in < 0 || w_in >= width) {
                        continue;
                    }
                    int input_idx = d_in * height * width + h_in * width + w_in;
                    sum += input[input_offset + input_idx];
                }
            }
        }
    }
    int output_offset = d * height * width * out_channels + h * width * out_channels + w * out_channels;
    output[output_offset] = sum;
}
"""

# Load the CUDA C++ kernel
conv3d_kernel = load_inline(
    name="conv3d_kernel",
    cpp_sources=cpp_sources,
    cuda_sources=[],
    functions=["conv3d_kernel"],
    verbose=False
)

# Custom CUDA C++ kernel for hardswish activation
cpp_sources_hardswish = """
#include <cuda_runtime.h>

__global__ void hardswish_kernel(
    const float* input,
    float* output,
    int input_size
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= input_size) return;
    float val = input[idx];
    output[idx] = val * (val + 3.0f) / 6.0f;
}
"""

# Load the CUDA C++ kernel
hardswish_kernel = load_inline(
    name="hardswish_kernel",
    cpp_sources=cpp_sources_hardswish,
    cuda_sources=[],
    functions=["hardswish_kernel"],
    verbose=False
)

# Custom CUDA C++ kernel for group normalization
cpp_sources_group_norm = """
#include <cuda_runtime.h>

__global__ void group_norm_kernel(
    const float* input,
    const float* gamma,
    const float* beta,
    float* output,
    int in_channels,
    int num_groups,
    int group_size,
    int batch_size,
    int depth,
    int height,
    int width
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int group_id = pid / (depth * height * width);
    int d = (pid / (height * width)) % depth;
    int h = (pid / width) % height;
    int w = pid % width;
    int offset = group_id * group_size + d * height * width + h * width + w;
    float val = input[offset];
    float gamma_val = gamma[group_id];
    float beta_val = beta[group_id];
    output[offset] = val * gamma_val + beta_val;
}
"""

# Load the CUDA C++ kernel
group_norm_kernel = load_inline(
    name="group_norm_kernel",
    cpp_sources=cpp_sources_group_norm,
    cuda_sources=[],
    functions=["group_norm_kernel"],
    verbose=False
)

# Custom CUDA C++ kernel for mean pooling
cpp_sources_mean_pooling = """
#include <cuda_runtime.h>

__global__ void mean_pooling_kernel(
    const float* input,
    float* output,
    int in_channels,
    int batch_size,
    int depth,
    int height,
    int width
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int batch_id = pid / (depth * height * width);
    int group_id = (pid / width) % (depth * height);
    int offset = batch_id * depth * height * width + group_id * width + pid % width;
    float val = input[offset];
    output[batch_id * in_channels + group_id * width + pid % width] = val / (depth * height * width);
}
"""

# Load the CUDA C++ kernel
mean_pooling_kernel = load_inline(
    name="mean_pooling_kernel",
    cpp_sources=cpp_sources_mean_pooling,
    cuda_sources=[],
    functions=["mean_pooling_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups=4, bias=True):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.num_groups = num_groups
        self.bias = bias

        # Register buffers for group norm
        self.register_buffer('gamma', torch.ones(out_channels))
        self.register_buffer('beta', torch.zeros(out_channels))

    def forward(self, x):
        # 1. Conv3D
        batch_size, in_channels, depth, height, width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride_d = stride_h = stride_w = 1
        padding_d = padding_h = padding_w = (kernel_size - 1) // 2
        dilation_d = dilation_h = dilation_w = 1

        # Launch conv3d kernel
        grid = (depth * height * width,)
        conv3d_kernel[grid, (1,)](
            x.data_ptr(), x.data_ptr(),
            in_channels, out_channels, kernel_size,
            stride_d, stride_h, stride_w,
            padding_d, padding_h, padding_w,
            dilation_d, dilation_h, dilation_w,
            batch_size, depth, height, width
        )

        # 2. HardSwish activation
        x = x.contiguous()
        grid = (x.numel(),)
        hardswish_kernel[grid, (1,)](x.data_ptr(), x.data_ptr(), x.numel())

        # 3. GroupNorm
        grid = (depth * height * width,)
        group_norm_kernel[grid, (1,)](
            x.data_ptr(), self.gamma.data_ptr(), self.beta.data_ptr(), x.data_ptr(),
            in_channels, self.num_groups, (in_channels // self.num_groups),
            batch_size, depth, height, width
        )

        # 4. Mean pooling across spatial dimensions
        grid = (batch_size,)
        mean_pooling_kernel[grid, (1,)](
            x.data_ptr(), x.data_ptr(),
            in_channels,
            batch_size, depth, height, width
        )

        return x