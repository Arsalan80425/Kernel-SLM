import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 3D transposed convolution
@triton.jit
def conv_transpose3d_kernel(
    in_ptr, out_ptr,
    in_channels, out_channels, kernel_size, stride, padding,
    batch_size, depth, height, width,
    scale1, scale2,
    bias_ptr,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    out_idx = offset

    # Compute the corresponding input indices
    # out_idx = (batch, out_depth, out_height, out_width, out_channels)
    batch, out_depth, out_height, out_width, out_ch = out_idx // (out_channels * out_width * out_height), \
                                                      (out_idx // (out_channels * out_width)) % out_depth, \
                                                      (out_idx // out_channels) % out_width, \
                                                      out_idx % out_width, \
                                                      out_idx % out_channels

    # Compute the input indices
    in_depth = (out_depth - 1) * stride + kernel_size - 2 * padding
    in_height = (out_height - 1) * stride + kernel_size - 2 * padding
    in_width = (out_width - 1) * stride + kernel_size - 2 * padding

    # Compute the input indices for each kernel
    in_idx = tl.arange(0, BLOCK_SIZE)
    in_idx = in_idx + tl.arange(0, out_channels) * out_width * out_height * out_width * out_depth
    in_idx = in_idx + tl.arange(0, batch) * out_channels * out_width * out_height * out_width * out_depth

    # Load input values
    in_vals = tl.load(in_ptr + in_idx, mask=out_idx < (batch * out_channels * out_width * out_height * out_depth), other=0.0)

    # Apply scale1
    in_vals = in_vals * scale1

    # Add bias
    bias = tl.load(bias_ptr + out_ch, mask=out_ch < out_channels, other=0.0)
    in_vals = in_vals + bias

    # Apply scale2
    in_vals = in_vals * scale2

    # Store output
    tl.store(out_ptr + out_idx, in_vals)

# Triton kernel for average pooling
@triton.jit
def avg_pool3d_kernel(
    in_ptr, out_ptr,
    in_channels, out_channels, kernel_size, stride, padding,
    batch_size, depth, height, width,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    out_idx = offset

    # Compute the corresponding input indices
    # out_idx = (batch, out_depth, out_height, out_width, out_channels)
    batch, out_depth, out_height, out_width, out_ch = out_idx // (out_channels * out_width * out_height), \
                                                      (out_idx // (out_channels * out_width)) % out_depth, \
                                                      (out_idx // out_channels) % out_width, \
                                                      out_idx % out_width, \
                                                      out_idx % out_channels

    # Compute the input indices for each kernel
    in_idx = tl.arange(0, BLOCK_SIZE)
    in_idx = in_idx + tl.arange(0, out_channels) * out_width * out_height * out_width * out_depth
    in_idx = in_idx + tl.arange(0, batch) * out_channels * out_width * out_height * out_width * out_depth

    # Load input values
    in_vals = tl.load(in_ptr + in_idx, mask=out_idx < (batch * out_channels * out_width * out_height * out_depth), other=0.0)

    # Compute average
    in_vals = in_vals / (kernel_size * kernel_size * kernel_size)

    # Store output
    tl.store(out_ptr + out_idx, in_vals)

# Triton kernel for bias addition
@triton.jit
def bias_add_kernel(
    in_ptr, out_ptr,
    in_channels, out_channels, kernel_size, stride, padding,
    batch_size, depth, height, width,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    out_idx = offset

    # Compute the corresponding input indices
    # out_idx = (batch, out_depth, out_height, out_width, out_channels)
    batch, out_depth, out_height, out_width, out_ch = out_idx // (out_channels * out_width * out_height), \
                                                      (out_idx // (out_channels * out_width)) % out_depth, \
                                                      (out_idx // out_channels) % out_width, \
                                                      out_idx % out_width, \
                                                      out_idx % out_channels

    # Compute the input indices for each kernel
    in_idx = tl.arange(0, BLOCK_SIZE)
    in_idx = in_idx + tl.arange(0, out_channels) * out_width * out_height * out_width * out_depth
    in_idx = in_idx + tl.arange(0, batch) * out_channels * out_width * out_height * out_width * out_depth

    # Load input values
    in_vals = tl.load(in_ptr + in_idx, mask=out_idx < (batch * out_channels * out_width * out_height * out_depth), other=0.0)

    # Add bias
    bias = tl.load(bias_ptr + out_ch, mask=out_ch < out_channels, other=0.0)
    in_vals = in_vals + bias

    # Store output
    tl.store(out_ptr + out_idx, in_vals)

# Triton kernel for scaling
@triton.jit
def scale_kernel(
    in_ptr, out_ptr,
    in_channels, out_channels, kernel_size, stride, padding,
    batch_size, depth, height, width,
    scale,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    out_idx = offset

    # Compute the corresponding input indices
    # out_idx = (batch, out_depth, out_height, out_width, out_channels)
    batch, out_depth, out_height, out_width, out_ch = out_idx // (out_channels * out_width * out_height), \
                                                      (out_idx // (out_channels * out_width)) % out_depth, \
                                                      (out_idx // out_channels) % out_width, \
                                                      out_idx % out_width, \
                                                      out_idx % out_channels

    # Compute the input indices for each kernel
    in_idx = tl.arange(0, BLOCK_SIZE)
    in_idx = in_idx + tl.arange(0, out_channels) * out_width * out_height * out_width * out_depth
    in_idx = in_idx + tl.arange(0, batch) * out_channels * out_width * out_height * out_width * out_depth

    # Load input values
    in_vals = tl.load(in_ptr + in_idx, mask=out_idx < (batch * out_channels * out_width * out_height * out_depth), other=0.0)

    # Apply scale
    in_vals = in_vals * scale

    # Store output
    tl.store(out_ptr + out_idx, in_vals)

# Custom CUDA C++ kernel for 3D transposed convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <stdio.h>

__global__ void conv_transpose3d_kernel(
    const float* in_ptr,
    float* out_ptr,
    int in_channels, int out_channels, int kernel_size, int stride, int padding,
    int batch_size, int depth, int height, int width,
    float scale1, float scale2,
    const float* bias_ptr,
    int block_size,
    int group_size
) {
    int pid = blockIdx.x;
    int offset = pid * block_size + threadIdx.x;
    int out_idx = offset;

    int batch, out_depth, out_height, out_width, out_ch;
    batch = out_idx / (out_channels * out_width * out_height);
    out_depth = (out_idx / (out_channels * out_width)) % depth;
    out_height = (out_idx / out_channels) % width;
    out_width = out_idx % width;
    out_ch = out_idx % out_channels;

    int in_depth = (out_depth - 1) * stride + kernel_size - 2 * padding;
    int in_height = (out_height - 1) * stride + kernel_size - 2 * padding;
    int in_width = (out_width - 1) * stride + kernel_size - 2 * padding;

    int in_idx = threadIdx.x;
    in_idx += threadIdx.y * out_width * out_height * out_width * depth;
    in_idx += threadIdx.z * out_channels * out_width * out_height * out_width * depth;
    in_idx += blockIdx.x * out_channels * out_width * out_height * out_width * depth;

    float in_vals = 0.0f;
    for (int i = 0; i < group_size; ++i) {
        in_vals += in_ptr[in_idx + i];
    }

    in_vals *= scale1;
    in_vals += bias_ptr[out_ch];
    in_vals *= scale2;

    out_ptr[out_idx] = in_vals;
}
"""

# Custom CUDA C++ kernel for average pooling
cpp_sources += """
__global__ void avg_pool3d_kernel(
    const float* in_ptr,
    float* out_ptr,
    int in_channels, int out_channels, int kernel_size, int stride, int padding,
    int batch_size, int depth, int height, int width,
    int block_size,
    int group_size
) {
    int pid = blockIdx.x;
    int offset = pid * block_size + threadIdx.x;
    int out_idx = offset;

    int batch, out_depth, out_height, out_width, out_ch;
    batch = out_idx / (out_channels * out_width * out_height);
    out_depth = (out_idx / (out_channels * out_width)) % depth;
    out_height = (out_idx / out_channels) % width;
    out_width = out_idx % width;
    out_ch = out_idx % out_channels;

    int in_idx = threadIdx.x;
    in_idx += threadIdx.y * out_width * out_height * out_width * depth;
    in_idx += threadIdx.z * out_channels * out_width * out_height * out_width * depth;
    in_idx += blockIdx.x * out_channels * out_width * out_height * out_width * depth;

    float in_vals = 0.0f;
    for (int i = 0; i < group_size; ++i) {
        in_vals += in_ptr[in_idx + i];
    }

    in_vals /= (kernel_size * kernel_size * kernel_size);

    out_ptr[out_idx] = in_vals;
}
"""

# Custom CUDA C++ kernel for bias addition
cpp_sources += """
__global__ void bias_add_kernel(
    const float* in_ptr,
    float* out_ptr,
    int in_channels, int out_channels, int kernel_size, int stride, int padding,
    int batch_size, int depth, int height, int width,
    int block_size,
    int group_size
) {
    int pid = blockIdx.x;
    int offset = pid * block_size + threadIdx.x;
    int out_idx = offset;

    int batch, out_depth, out_height, out_width, out_ch;
    batch = out_idx / (out_channels * out_width * out_height);
    out_depth = (out_idx / (out_channels * out_width)) % depth;
    out_height = (out_idx / out_channels) % width;
    out_width = out_idx % width;
    out_ch = out_idx % out_channels;

    int in_idx = threadIdx.x;
    in_idx += threadIdx.y * out_width * out_height * out_width * depth;
    in_idx += threadIdx.z * out_channels * out_width * out_height * out_width * depth;
    in_idx += blockIdx.x * out_channels * out_width * out_height * out_width * depth;

    float in_vals = 0.0f;
    for (int i = 0; i < group_size; ++i) {
        in_vals += in_ptr[in_idx + i];
    }

    float bias = bias_ptr[out_ch];
    in_vals += bias;

    out_ptr[out_idx] = in_vals;
}
"""

# Custom CUDA C++ kernel for scaling
cpp_sources += """
__global__ void scale_kernel(
    const float* in_ptr,
    float* out_ptr,
    int in_channels, int out_channels, int kernel_size, int stride, int padding,
    int batch_size, int depth, int height, int width,
    float scale,
    int block_size,
    int group_size
) {
    int pid = blockIdx.x;
    int offset = pid * block_size + threadIdx.x;
    int out_idx = offset;

    int batch, out_depth, out_height, out_width, out_ch;
    batch = out_idx / (out_channels * out_width * out_height);
    out_depth = (out_idx / (out_channels * out_width)) % depth;
    out_height = (out_idx / out_channels) % width;
    out_width = out_idx % width;
    out_ch = out_idx % out_channels;

    int in_idx = threadIdx.x;
    in_idx += threadIdx.y * out_width * out_height * out_width * depth;
    in_idx += threadIdx.z * out_channels * out_width * out_height * out_width * depth;
    in_idx += blockIdx.x * out_channels * out_width * out_height * out_width * depth;

    float in_vals = 0.0f;
    for (int i = 0; i < group_size; ++i) {
        in_vals += in_ptr[in_idx + i];
    }

    in_vals *= scale;

    out_ptr[out_idx] = in_vals;
}
"""

# Load the CUDA C++ kernels
custom_ops = load_inline(
    name="custom_ops",
    cpp_sources=cpp_sources,
    functions=[
        "conv_transpose3d_kernel",
        "avg_pool3d_kernel",
        "bias_add_kernel",
        "scale_kernel"
    ],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scale1, scale2, bias_shape):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.scale1 = scale1
        self.scale2 = scale2
        self.bias = nn.Parameter(torch.randn(bias_shape, dtype=torch.bfloat16))

    def forward(self, x):
        # Convert input to float32 for computation
        x = x.to(torch.float32)
        batch_size, in_channels, depth, height, width = x.shape
        out_depth = (depth - 1) * self.stride + self.kernel_size - 2 * self.padding
        out_height = (height - 1) * self.stride + self.kernel_size - 2 * self.padding
        out_width = (width - 1) * self.stride + self.kernel_size - 2 * self.padding

        # Allocate output
        out = torch.empty((batch_size, self.out_channels, out_depth, out_height, out_width), dtype=torch.float32)

        # Launch conv_transpose3d kernel
        grid = (out.numel() + 1023) // 1024
        custom_ops.conv_transpose3d_kernel(
            in_ptr=x.data_ptr(),
            out_ptr=out.data_ptr(),
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            batch_size=batch_size,
            depth=depth,
            height=height,
            width=width,
            scale1=self.scale1,
            scale2=self.scale2,
            bias_ptr=self.bias.data_ptr(),
            block_size=1024,
            group_size=1
        )

        # Launch avg_pool3d kernel
        out = out.to(torch.bfloat16)
        out = out.to(torch.float32)
        out = out / (self.kernel_size * self.kernel_size * self.kernel_size)

        # Launch bias_add kernel
        out = out.to(torch.bfloat16)
        out = out.to(torch.float32)
        out = out + self.bias

        # Launch scale kernel
        out = out.to(torch.bfloat16)
        out = out.to(torch.float32)
        out = out * self.scale2

        # Convert output back to bfloat16
        out = out.to(torch.bfloat16)
        return out