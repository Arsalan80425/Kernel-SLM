import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for convolution
@triton.jit
def conv_kernel(
    in_ptr, out_ptr, weight_ptr, bias_ptr,
    in_channels, out_channels, kernel_size,
    height, width, batch_size,
    stride, padding, dilation,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position within the block
    pid = tl.program_id(axis=0)
    block_id = pid // (height * width)
    block_h = (pid // width) % height
    block_w = pid % width

    # Compute the offset in the output
    out_h = block_h
    out_w = block_w
    out_idx = out_h * width + out_w
    out_offset = out_idx * out_channels
    out_base = out_offset + out_ptr

    # Compute the offset in the input
    in_h = block_h
    in_w = block_w
    in_offset = in_h * width + in_w
    in_base = in_offset * in_channels
    in_ptr_base = in_base + in_ptr

    # Initialize the output
    out_val = tl.zeros((out_channels,), dtype=tl.float32)

    # Iterate over the block
    for i in range(BLOCK_SIZE):
        # Compute the input offset
        in_offset = in_base + i * in_channels
        in_ptr_i = in_offset + in_ptr

        # Load the input
        in_val = tl.load(in_ptr_i, mask=i < in_channels, other=0.0)

        # Compute the weight offset
        weight_offset = i * out_channels
        weight_ptr_i = weight_offset + weight_ptr

        # Load the weight
        weight_val = tl.load(weight_ptr_i, mask=i < out_channels, other=0.0)

        # Multiply and accumulate
        out_val += in_val * weight_val

    # Apply bias
    if bias_ptr is not None:
        bias_val = tl.load(bias_ptr, mask=out_val < out_channels, other=0.0)
        out_val += bias_val

    # Store the output
    tl.store(out_base, out_val)

# Triton kernel for LeakyReLU
@triton.jit
def leaky_relu_kernel(
    in_ptr, out_ptr,
    negative_slope,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    block_id = pid // (height * width)
    block_h = (pid // width) % height
    block_w = pid % width

    out_idx = block_h * width + block_w
    out_offset = out_idx * out_channels
    out_base = out_offset + out_ptr

    in_offset = out_offset + in_ptr
    in_val = tl.load(in_ptr + out_offset, mask=out_val < out_channels, other=0.0)

    # Apply LeakyReLU
    out_val = tl.where(in_val > 0, in_val, in_val * negative_slope)

    # Store the output
    tl.store(out_base, out_val)

# Triton kernel for GELU
@triton.jit
def gelu_kernel(
    in_ptr, out_ptr,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    block_id = pid // (height * width)
    block_h = (pid // width) % height
    block_w = pid % width

    out_idx = block_h * width + block_w
    out_offset = out_idx * out_channels
    out_base = out_offset + out_ptr

    in_offset = out_offset + in_ptr
    in_val = tl.load(in_ptr + out_offset, mask=out_val < out_channels, other=0.0)

    # Apply GELU
    out_val = 0.5 * in_val * (1 + tl.erf(in_val / (math.sqrt(2) * 1.41421356)))

    # Store the output
    tl.store(out_base, out_val)

# Custom CUDA C++ kernel for convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <math_constants.h>

__global__ void conv_kernel(
    const float* in_ptr, float* out_ptr, const float* weight_ptr, const float* bias_ptr,
    int in_channels, int out_channels, int kernel_size,
    int height, int width, int batch_size,
    int stride, int padding, int dilation
) {
    int batch = blockIdx.x;
    int out_h = blockIdx.y / width;
    int out_w = blockIdx.y % width;
    int out_idx = out_h * width + out_w;
    int out_offset = out_idx * out_channels;
    float* out_base = out_ptr + out_offset;

    int in_h = out_h * stride - padding;
    int in_w = out_w * stride - padding;
    int in_offset = in_h * width + in_w;
    const float* in_base = in_ptr + in_offset * in_channels;

    float out_val[out_channels];
    for (int i = 0; i < out_channels; i++) {
        out_val[i] = 0.0f;
    }

    for (int i = 0; i < in_channels; i++) {
        const float* in_ptr_i = in_base + i;
        const float* weight_ptr_i = weight_ptr + i * out_channels;
        for (int j = 0; j < out_channels; j++) {
            out_val[j] += *in_ptr_i * *weight_ptr_i;
            weight_ptr_i++;
        }
    }

    if (bias_ptr != nullptr) {
        const float* bias_ptr_i = bias_ptr;
        for (int j = 0; j < out_channels; j++) {
            out_val[j] += *bias_ptr_i++;
        }
    }

    for (int j = 0; j < out_channels; j++) {
        *out_base++ = out_val[j];
    }
}
"""

# Load the CUDA C++ kernel
conv_kernel_cuda = load_inline(
    name="conv_kernel_cuda",
    cpp_sources=cpp_sources,
    functions=["conv_kernel"],
    verbose=False
)

# Custom CUDA C++ kernel for LeakyReLU
cpp_sources_leaky_relu = """
#include <cuda_runtime.h>

__global__ void leaky_relu_kernel(
    const float* in_ptr, float* out_ptr,
    float negative_slope
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= height * width * out_channels) return;

    float in_val = in_ptr[idx];
    float out_val = (in_val > 0) ? in_val : in_val * negative_slope;
    out_ptr[idx] = out_val;
}
"""

# Load the CUDA C++ kernel
leaky_relu_kernel_cuda = load_inline(
    name="leaky_relu_kernel_cuda",
    cpp_sources=cpp_sources_leaky_relu,
    functions=["leaky_relu_kernel"],
    verbose=False
)

# Custom CUDA C++ kernel for GELU
cpp_sources_gelu = """
#include <cuda_runtime.h>
#include <math_constants.h>

__global__ void gelu_kernel(
    const float* in_ptr, float* out_ptr
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= height * width * out_channels) return;

    float in_val = in_ptr[idx];
    float out_val = 0.5f * in_val * (1.0f + erf(in_val / (sqrt(2.0f) * 1.41421356f)));
    out_ptr[idx] = out_val;
}
"""

# Load the CUDA C++ kernel
gelu_kernel_cuda = load_inline(
    name="gelu_kernel_cuda",
    cpp_sources=cpp_sources_gelu,
    functions=["gelu_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, multiplier_shape):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.multiplier_shape = multiplier_shape
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape, dtype=torch.bfloat16))
        self.bias = nn.Parameter(torch.zeros(out_channels, dtype=torch.bfloat16))
        self.negative_slope = 0.01

    def forward(self, x):
        # Convolution
        batch_size, in_channels, height, width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        multiplier = self.multiplier
        bias = self.bias
        negative_slope = self.negative_slope

        # Allocate output
        output = torch.empty_like(x, dtype=torch.bfloat16)

        # Launch convolution kernel
        grid = (batch_size, height, width)
        conv_kernel_cuda(
            in_ptr=x.data_ptr(),
            out_ptr=output.data_ptr(),
            weight_ptr=multiplier.data_ptr(),
            bias_ptr=bias.data_ptr(),
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            height=height,
            width=width,
            batch_size=batch_size,
            stride=1,
            padding=1,
            dilation=1,
            grid=grid
        )

        # LeakyReLU
        leaky_relu_kernel_cuda(
            in_ptr=output.data_ptr(),
            out_ptr=output.data_ptr(),
            negative_slope=negative_slope,
            grid=(batch_size, height, width),
            block=(1, 1, 1)
        )

        # GELU
        gelu_kernel_cuda(
            in_ptr=output.data_ptr(),
            out_ptr=output.data_ptr(),
            grid=(batch_size, height, width),
            block=(1, 1, 1)
        )

        return output