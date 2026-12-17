import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for ConvTranspose3d
@triton.jit
def conv_transpose3d_kernel(
    in_ptr, out_ptr,
    in_channels, out_channels, kernel_size, stride, padding,
    batch_size, depth, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    out_idx = offset

    # Compute the input indices
    in_idx = tl.load(out_idx + in_ptr)
    in_idx = tl.reshape(in_idx, (batch_size, out_channels, depth, height, width))

    # Compute the output indices
    out_idx = tl.reshape(out_idx, (batch_size, out_channels, depth, height, width))

    # Apply ConvTranspose3d operation
    for d in range(depth):
        for h in range(height):
            for w in range(width):
                for c in range(out_channels):
                    for in_c in range(in_channels):
                        # Compute the input indices
                        in_d = d - padding
                        in_h = h - padding
                        in_w = w - padding
                        if in_d < 0 or in_d >= depth or in_h < 0 or in_h >= height or in_w < 0 or in_w >= width:
                            continue
                        in_idx = in_d * height * width + in_h * width + in_w
                        in_idx = in_idx * in_channels + in_c
                        in_val = tl.load(in_ptr + in_idx)
                        out_idx = out_idx * out_channels + c
                        out_val = out_idx + in_val
                        tl.store(out_ptr + out_idx, out_val)

# Triton kernel for mean pooling across depth
@triton.jit
def mean_pool3d_kernel(
    in_ptr, out_ptr,
    in_channels, out_channels, depth, height, width,
    batch_size,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    out_idx = offset

    # Compute the input indices
    in_idx = tl.load(out_idx + in_ptr)
    in_idx = tl.reshape(in_idx, (batch_size, out_channels, depth, height, width))

    # Compute the output indices
    out_idx = tl.reshape(out_idx, (batch_size, out_channels, height, width))

    # Apply mean pooling across depth
    for h in range(height):
        for w in range(width):
            for c in range(out_channels):
                for b in range(batch_size):
                    total = 0.0
                    count = 0
                    for d in range(depth):
                        in_idx = d * height * width + h * width + w
                        in_idx = in_idx * out_channels + c
                        in_idx = in_idx * batch_size + b
                        total += tl.load(in_ptr + in_idx)
                        count += 1
                    mean = total / count
                    out_idx = out_idx * out_channels + c
                    out_idx = out_idx * batch_size + b
                    tl.store(out_ptr + out_idx, mean)

# Triton kernel for bias addition
@triton.jit
def bias_add_kernel(
    in_ptr, out_ptr,
    in_channels, out_channels, height, width,
    batch_size,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    out_idx = offset

    # Compute the input indices
    in_idx = tl.load(out_idx + in_ptr)
    in_idx = tl.reshape(in_idx, (batch_size, out_channels, height, width))

    # Compute the output indices
    out_idx = tl.reshape(out_idx, (batch_size, out_channels, height, width))

    # Apply bias addition
    for h in range(height):
        for w in range(width):
            for c in range(out_channels):
                for b in range(batch_size):
                    in_idx = h * width + w
                    in_idx = in_idx * out_channels + c
                    in_idx = in_idx * batch_size + b
                    in_val = tl.load(in_ptr + in_idx)
                    out_val = in_val + tl.load(out_ptr + in_idx)
                    tl.store(out_ptr + in_idx, out_val)

# Triton kernel for softmax
@triton.jit
def softmax_kernel(
    in_ptr, out_ptr,
    in_channels, height, width,
    batch_size,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    out_idx = offset

    # Compute the input indices
    in_idx = tl.load(out_idx + in_ptr)
    in_idx = tl.reshape(in_idx, (batch_size, in_channels, height, width))

    # Compute the output indices
    out_idx = tl.reshape(out_idx, (batch_size, in_channels, height, width))

    # Apply softmax
    for h in range(height):
        for w in range(width):
            for c in range(in_channels):
                for b in range(batch_size):
                    in_idx = h * width + w
                    in_idx = in_idx * in_channels + c
                    in_idx = in_idx * batch_size + b
                    in_val = tl.load(in_ptr + in_idx)
                    max_val = tl.max(in_val)
                    exp_val = tl.exp(in_val - max_val)
                    sum_exp = tl.sum(exp_val)
                    out_val = exp_val / sum_exp
                    tl.store(out_ptr + in_idx, out_val)

# Triton kernel for tanh
@triton.jit
def tanh_kernel(
    in_ptr, out_ptr,
    in_channels, height, width,
    batch_size,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    out_idx = offset

    # Compute the input indices
    in_idx = tl.load(out_idx + in_ptr)
    in_idx = tl.reshape(in_idx, (batch_size, in_channels, height, width))

    # Compute the output indices
    out_idx = tl.reshape(out_idx, (batch_size, in_channels, height, width))

    # Apply tanh
    for h in range(height):
        for w in range(width):
            for c in range(in_channels):
                for b in range(batch_size):
                    in_idx = h * width + w
                    in_idx = in_idx * in_channels + c
                    in_idx = in_idx * batch_size + b
                    in_val = tl.load(in_ptr + in_idx)
                    out_val = tl.tanh(in_val)
                    tl.store(out_ptr + in_idx, out_val)

# Triton kernel for scaling
@triton.jit
def scale_kernel(
    in_ptr, out_ptr,
    in_channels, height, width,
    batch_size,
    scaling_factor,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    out_idx = offset

    # Compute the input indices
    in_idx = tl.load(out_idx + in_ptr)
    in_idx = tl.reshape(in_idx, (batch_size, in_channels, height, width))

    # Compute the output indices
    out_idx = tl.reshape(out_idx, (batch_size, in_channels, height, width))

    # Apply scaling
    for h in range(height):
        for w in range(width):
            for c in range(in_channels):
                for b in range(batch_size):
                    in_idx = h * width + w
                    in_idx = in_idx * in_channels + c
                    in_idx = in_idx * batch_size + b
                    in_val = tl.load(in_ptr + in_idx)
                    out_val = in_val * scaling_factor
                    tl.store(out_ptr + in_idx, out_val)

# Custom CUDA C++ kernel for ConvTranspose3d
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <stdio.h>

__global__ void conv_transpose3d_kernel(
    const float* in,
    float* out,
    int in_channels, int out_channels, int kernel_size, int stride, int padding,
    int batch_size, int depth, int height, int width
) {
    int b = blockIdx.x;
    int c = threadIdx.x;
    int d = threadIdx.y;
    int h = threadIdx.z;
    int w = threadIdx.w;

    int in_d = d - padding;
    int in_h = h - padding;
    int in_w = w - padding;

    if (in_d < 0 || in_d >= depth || in_h < 0 || in_h >= height || in_w < 0 || in_w >= width) {
        return;
    }

    int in_idx = in_d * height * width + in_h * width + in_w;
    in_idx = in_idx * in_channels + c;
    in_idx = in_idx * batch_size + b;

    int out_idx = out_d * height * width + out_h * width + out_w;
    out_idx = out_idx * out_channels + c;
    out_idx = out_idx * batch_size + b;

    out[out_idx] = in[in_idx];
}
"""

# Custom CUDA C++ kernel for mean pooling across depth
cpp_sources += """
__global__ void mean_pool3d_kernel(
    const float* in,
    float* out,
    int in_channels, int out_channels, int depth, int height, int width,
    int batch_size
) {
    int b = blockIdx.x;
    int c = threadIdx.x;
    int h = threadIdx.y;
    int w = threadIdx.z;

    float total = 0.0f;
    int count = 0;

    for (int d = 0; d < depth; d++) {
        int in_idx = d * height * width + h * width + w;
        in_idx = in_idx * out_channels + c;
        in_idx = in_idx * batch_size + b;
        total += in[in_idx];
        count++;
    }

    float mean = total / count;
    int out_idx = h * width + w;
    out_idx = out_idx * out_channels + c;
    out_idx = out_idx * batch_size + b;
    out[out_idx] = mean;
}
"""

# Custom CUDA C++ kernel for bias addition
cpp_sources += """
__global__ void bias_add_kernel(
    const float* in,
    float* out,
    int in_channels, int out_channels, int height, int width,
    int batch_size
) {
    int b = blockIdx.x;
    int c = threadIdx.x;
    int h = threadIdx.y;
    int w = threadIdx.z;

    int in_idx = h * width + w;
    in_idx = in_idx * out_channels + c;
    in_idx = in_idx * batch_size + b;

    int out_idx = h * width + w;
    out_idx = out_idx * out_channels + c;
    out_idx = out_idx * batch_size + b;

    out[out_idx] = in[in_idx] + out[out_idx];
}
"""

# Custom CUDA C++ kernel for softmax
cpp_sources += """
__global__ void softmax_kernel(
    const float* in,
    float* out,
    int in_channels, int height, int width,
    int batch_size
) {
    int b = blockIdx.x;
    int c = threadIdx.x;
    int h = threadIdx.y;
    int w = threadIdx.z;

    float max_val = -1e9f;
    float sum_exp = 0.0f;

    for (int i = 0; i < in_channels; i++) {
        int in_idx = h * width + w;
        in_idx = in_idx * in_channels + i;
        in_idx = in_idx * batch_size + b;
        max_val = fmaxf(max_val, in[in_idx]);
    }

    for (int i = 0; i < in_channels; i++) {
        int in_idx = h * width + w;
        in_idx = in_idx * in_channels + i;
        in_idx = in_idx * batch_size + b;
        float exp_val = expf(in[in_idx] - max_val);
        sum_exp += exp_val;
    }

    for (int i = 0; i < in_channels; i++) {
        int in_idx = h * width + w;
        in_idx = in_idx * in_channels + i;
        in_idx = in_idx * batch_size + b;
        float exp_val = expf(in[in_idx] - max_val);
        out[out_idx] = exp_val / sum_exp;
    }
}
"""

# Custom CUDA C++ kernel for tanh
cpp_sources += """
__global__ void tanh_kernel(
    const float* in,
    float* out,
    int in_channels, int height, int width,
    int batch_size
) {
    int b = blockIdx.x;
    int c = threadIdx.x;
    int h = threadIdx.y;
    int w = threadIdx.z;

    int in_idx = h * width + w;
    in_idx = in_idx * in_channels + c;
    in_idx = in_idx * batch_size + b;

    int out_idx = h * width + w;
    out_idx = out_idx * in_channels + c;
    out_idx = out_idx * batch_size + b;

    out[out_idx] = tanhf(in[in_idx]);
}
"""

# Custom CUDA C++ kernel for scaling
cpp_sources += """
__global__ void scale_kernel(
    const float* in,
    float* out,
    int in_channels, int height, int width,
    int batch_size,
    float scaling_factor
) {
    int b = blockIdx.x;
    int c = threadIdx.x;
    int h = threadIdx.y;
    int w = threadIdx.z;

    int in_idx = h * width + w;
    in_idx = in_idx * in_channels + c;
    in_idx = in_idx * batch_size + b;

    int out_idx = h * width + w;
    out_idx = out_idx * in_channels + c;
    out_idx = out_idx * batch_size + b;

    out[out_idx] = in[in_idx] * scaling_factor;
}
"""

# Load the CUDA C++ kernels
cpp_extension = load_inline(
    name="model_new",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=[
        "conv_transpose3d_kernel",
        "mean_pool3d_kernel",
        "bias_add_kernel",
        "softmax_kernel",
        "tanh_kernel",
        "scale_kernel"
    ],
    extra_cflags=["-std=c++17"],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scaling_factor):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.scaling_factor = scaling_factor

    def forward(self, x):
        # ConvTranspose3d
        batch_size, in_channels, depth, height, width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding

        # Allocate output
        out = torch.empty_like(x)

        # Launch ConvTranspose3d kernel
        grid = (batch_size, out_channels, height, width)
        conv_transpose3d_kernel[grid](x, out, in_channels, out_channels, kernel_size, stride, padding, batch_size, depth, height, width)

        # Mean pooling across depth
        out = out.mean(dim=2, keepdim=True)

        # Bias addition
        out = out + self.bias

        # Softmax
        out = torch.softmax(out, dim=1)

        # Tanh
        out = torch.tanh(out)

        # Scaling
        out = out * self.scaling_factor

        return out