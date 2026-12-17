import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for convolution
@triton.jit
def conv_kernel(
    in_ptr, out_ptr, bias_ptr, scale_ptr,
    in_channels, out_channels, kernel_size,
    height, width, batch_size,
    stride, padding, dilation,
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
    off_c = tl.arange(0, out_channels)

    # Compute the input and output indices
    h = (off_h + padding) // stride
    w = (off_w + padding) // stride
    c = off_c
    b = off_b

    # Compute the input indices
    h_start = h - dilation
    w_start = w - dilation
    h_end = h_start + kernel_size * dilation
    w_end = w_start + kernel_size * dilation

    # Initialize the output
    out = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    # Iterate over the input channels
    for c_in in range(in_channels):
        # Compute the input indices
        h_in = h_start + c_in * dilation
        w_in = w_start + c_in * dilation

        # Load the input
        in_val = tl.load(in_ptr + b * in_channels * height * width + c_in * height * width + h_in * width + w_in, dtype=tl.float32)

        # Accumulate the input
        out += in_val

    # Add bias
    bias = tl.load(bias_ptr + off_c, dtype=tl.float32)
    out += bias

    # Multiply by scale
    scale = tl.load(scale_ptr + off_c, dtype=tl.float32)
    out *= scale

    # Apply sigmoid
    out = tl.sigmoid(out)

    # Store the output
    tl.store(out_ptr + b * out_channels * height * width + off_c * height * width + h * width + w, out)

# Triton kernel for group normalization
@triton.jit
def group_norm_kernel(
    in_ptr, out_ptr,
    in_channels, out_channels, num_groups,
    height, width, batch_size,
    eps: tl.constexpr,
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
    off_c = tl.arange(0, out_channels)

    # Compute the input and output indices
    h = (off_h + padding) // stride
    w = (off_w + padding) // stride
    c = off_c
    b = off_b

    # Compute the group index
    group_idx = (c // (out_channels // num_groups)) % num_groups

    # Compute the mean and variance for the group
    mean = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    var = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    # Iterate over the input channels
    for c_in in range(out_channels):
        # Compute the input indices
        h_in = h_start + c_in * dilation
        w_in = w_start + c_in * dilation

        # Load the input
        in_val = tl.load(in_ptr + b * in_channels * height * width + c_in * height * width + h_in * width + w_in, dtype=tl.float32)

        # Accumulate the mean and variance
        mean += in_val
        var += in_val * in_val

    # Compute the mean and variance
    mean /= BLOCK_SIZE
    var /= BLOCK_SIZE
    var -= mean * mean

    # Compute the standard deviation
    std = tl.sqrt(var + eps)

    # Normalize the input
    out = (in_val - mean) / std

    # Store the output
    tl.store(out_ptr + b * out_channels * height * width + off_c * height * width + h * width + w, out)

# Custom CUDA C++ kernel for convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void conv_kernel(
    const float* in,
    float* out,
    const float* bias,
    const float* scale,
    int in_channels,
    int out_channels,
    int kernel_size,
    int height,
    int width,
    int batch_size,
    int stride,
    int padding,
    int dilation
) {
    int b = blockIdx.x;
    int c = threadIdx.x;
    int h = threadIdx.y;
    int w = threadIdx.z;

    int h_start = h - dilation;
    int w_start = w - dilation;
    int h_end = h_start + kernel_size * dilation;
    int w_end = w_start + kernel_size * dilation;

    float val = 0.0f;
    for (int c_in = 0; c_in < in_channels; ++c_in) {
        int h_in = h_start + c_in * dilation;
        int w_in = w_start + c_in * dilation;
        val += in[b * in_channels * height * width + c_in * height * width + h_in * width + w_in];
    }

    val += bias[c];
    val *= scale[c];
    val = 1.0f / (1.0f + exp(-val));
    out[b * out_channels * height * width + c * height * width + h * width + w] = val;
}
"""

# Load the CUDA C++ kernel
conv_kernel_cuda = load_inline(
    name="conv_kernel",
    cpp_sources=cpp_sources,
    cuda_sources=[],
    functions=["conv_kernel"],
    verbose=False
)

# Custom CUDA C++ kernel for group normalization
cpp_sources_group_norm = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void group_norm_kernel(
    const float* in,
    float* out,
    int in_channels,
    int out_channels,
    int num_groups,
    int height,
    int width,
    int batch_size,
    float eps
) {
    int b = blockIdx.x;
    int c = threadIdx.x;
    int h = threadIdx.y;
    int w = threadIdx.z;

    int group_idx = (c / (out_channels / num_groups)) % num_groups;
    int group_size = out_channels / num_groups;

    float mean = 0.0f;
    float var = 0.0f;
    for (int i = 0; i < group_size; ++i) {
        int c_in = c + i;
        int idx = b * in_channels * height * width + c_in * height * width + h * width + w;
        mean += in[idx];
        var += in[idx] * in[idx];
    }

    mean /= group_size;
    var /= group_size;
    var -= mean * mean;
    float std = sqrt(var + eps);

    float val = (in[b * in_channels * height * width + c * height * width + h * width + w] - mean) / std;
    out[b * out_channels * height * width + c * height * width + h * width + w] = val;
}
"""

# Load the CUDA C++ kernel for group normalization
group_norm_kernel_cuda = load_inline(
    name="group_norm_kernel",
    cpp_sources=cpp_sources_group_norm,
    cuda_sources=[],
    functions=["group_norm_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups, bias_shape, scale_shape):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.num_groups = num_groups
        self.bias_shape = bias_shape
        self.scale_shape = scale_shape

        # Initialize bias and scale parameters
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scale = nn.Parameter(torch.randn(scale_shape))

    def forward(self, x):
        # Ensure input is in BF16
        x = x.to(torch.bfloat16)

        # Allocate output tensor
        output = torch.empty_like(x)

        # Launch convolution kernel
        grid = (x.shape[0],)
        conv_kernel_cuda(
            in=x,
            out=output,
            bias=self.bias,
            scale=self.scale,
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_size=self.kernel_size,
            height=x.shape[2],
            width=x.shape[3],
            batch_size=x.shape[0],
            stride=1,
            padding=1,
            dilation=1,
            grid=grid
        )

        # Launch group normalization kernel
        grid = (x.shape[0],)
        group_norm_kernel_cuda(
            in=output,
            out=output,
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            num_groups=self.num_groups,
            height=x.shape[2],
            width=x.shape[3],
            batch_size=x.shape[0],
            eps=1e-5,
            grid=grid
        )

        # Convert back to original dtype
        output = output.to(x.dtype)

        return output