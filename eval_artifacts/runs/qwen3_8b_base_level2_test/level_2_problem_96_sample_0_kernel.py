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
    BLOCK_SIZE: tl.constexpr
):
    # Compute the 3D index
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x, y, z = offset // (width * height), (offset // width) % height, offset % width
    x = x - padding
    y = y - padding
    z = z - padding

    # Compute the output indices
    out_x = x * stride
    out_y = y * stride
    out_z = z * stride

    # Compute the input indices
    in_x = x // kernel_size
    in_y = y // kernel_size
    in_z = z // kernel_size

    # Compute the output index
    out_idx = (out_x * height * width + out_y * width + out_z) + (batch_size * depth * height * width * out_channels)
    out_idx = out_idx + (in_channels * out_channels * depth * height * width * batch_size) * (in_x * height * width + in_y * width + in_z)

    # Load input and compute output
    in_val = tl.load(in_ptr + out_idx)
    out_val = in_val * 0.5  # Scale by 0.5
    tl.store(out_ptr + out_idx, out_val)

# Triton kernel for max pooling
@triton.jit
def max_pool3d_kernel(
    in_ptr, out_ptr,
    kernel_size,
    batch_size, depth, height, width,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x, y, z = offset // (width * height), (offset // width) % height, offset % width
    x = x
    y = y
    z = z

    # Compute the output indices
    out_idx = (x * height * width + y * width + z) + (batch_size * depth * height * width)
    out_idx = out_idx + (depth * height * width * batch_size) * (x // kernel_size * height * width + y // kernel_size * width + z // kernel_size)

    # Load input and compute max
    in_val = tl.load(in_ptr + out_idx)
    out_val = in_val
    tl.store(out_ptr + out_idx, out_val)

# Triton kernel for global average pooling
@triton.jit
def global_avg_pool3d_kernel(
    in_ptr, out_ptr,
    batch_size, depth, height, width,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x, y, z = offset // (width * height), (offset // width) % height, offset % width
    x = x
    y = y
    z = z

    # Compute the output indices
    out_idx = (x * height * width + y * width + z) + (batch_size * depth * height * width)
    out_idx = out_idx + (depth * height * width * batch_size) * (x // 1 * height * width + y // 1 * width + z // 1)

    # Load input and compute average
    in_val = tl.load(in_ptr + out_idx)
    out_val = in_val
    tl.store(out_ptr + out_idx, out_val)

# Triton kernel for clamp
@triton.jit
def clamp_kernel(
    in_ptr, out_ptr,
    clamp_min, clamp_max,
    batch_size, depth, height, width,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x, y, z = offset // (width * height), (offset // width) % height, offset % width
    x = x
    y = y
    z = z

    # Compute the output indices
    out_idx = (x * height * width + y * width + z) + (batch_size * depth * height * width)
    out_idx = out_idx + (depth * height * width * batch_size) * (x // 1 * height * width + y // 1 * width + z // 1)

    # Load input and compute clamp
    in_val = tl.load(in_ptr + out_idx)
    out_val = tl.where(in_val < clamp_min, clamp_min, in_val)
    out_val = tl.where(out_val > clamp_max, clamp_max, out_val)
    tl.store(out_ptr + out_idx, out_val)

# Custom CUDA C++ extension for the model
cpp_sources = """
#include <cuda_runtime.h>
#include <cublas_v2.h>

__global__ void conv_transpose3d_kernel(
    const float* in, float* out,
    int in_channels, int out_channels, int kernel_size, int stride, int padding,
    int batch_size, int depth, int height, int width
) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    int z = threadIdx.z + blockIdx.z * blockDim.z;
    int idx = (x * height * width + y * width + z) + (batch_size * depth * height * width * out_channels);
    idx = idx + (in_channels * out_channels * depth * height * width * batch_size) * (x / kernel_size * height * width + y / kernel_size * width + z / kernel_size);
    out[idx] = in[idx] * 0.5;
}

__global__ void max_pool3d_kernel(
    const float* in, float* out,
    int kernel_size,
    int batch_size, int depth, int height, int width
) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    int z = threadIdx.z + blockIdx.z * blockDim.z;
    int idx = (x * height * width + y * width + z) + (batch_size * depth * height * width);
    idx = idx + (depth * height * width * batch_size) * (x / kernel_size * height * width + y / kernel_size * width + z / kernel_size);
    out[idx] = in[idx];
}

__global__ void global_avg_pool3d_kernel(
    const float* in, float* out,
    int batch_size, int depth, int height, int width
) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    int z = threadIdx.z + blockIdx.z * blockDim.z;
    int idx = (x * height * width + y * width + z) + (batch_size * depth * height * width);
    idx = idx + (depth * height * width * batch_size) * (x / 1 * height * width + y / 1 * width + z / 1);
    out[idx] = in[idx];
}

__global__ void clamp_kernel(
    const float* in, float* out,
    float clamp_min, float clamp_max,
    int batch_size, int depth, int height, int width
) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    int z = threadIdx.z + blockIdx.z * blockDim.z;
    int idx = (x * height * width + y * width + z) + (batch_size * depth * height * width);
    idx = idx + (depth * height * width * batch_size) * (x / 1 * height * width + y / 1 * width + z / 1);
    out[idx] = (in[idx] < clamp_min) ? clamp_min : (in[idx] > clamp_max) ? clamp_max : in[idx];
}
"""

cuda_sources = """
#include <cuda_runtime.h>
#include <cublas_v2.h>
"""

functions = [
    'conv_transpose3d_kernel',
    'max_pool3d_kernel',
    'global_avg_pool3d_kernel',
    'clamp_kernel'
]

# Load the custom CUDA C++ extension
model_new = load_inline(
    name='model_new',
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    functions=functions,
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scale, maxpool_kernel_size):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.scale = scale
        self.maxpool_kernel_size = maxpool_kernel_size
        self.clamp_min = 0
        self.clamp_max = 1

    def forward(self, x):
        # Transposed 3D convolution
        batch_size, in_channels, depth, height, width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding
        scale = self.scale

        # Allocate output
        out = torch.empty_like(x)

        # Launch transposed 3D convolution kernel
        grid = (1, 1, 1)
        block = (1, 1, 1)
        model_new.conv_transpose3d_kernel(
            in=x, out=out,
            in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=stride, padding=padding,
            batch_size=batch_size, depth=depth, height=height, width=width,
            grid=grid, block=block, stream=torch.cuda.current_stream()
        )

        # Scale
        out = out * scale

        # Max pooling
        out = out.contiguous()
        out = out.view(batch_size, out_channels, depth, height, width)
        out = out.permute(0, 2, 3, 4, 1)
        out = out.contiguous()
        out = out.view(batch_size * depth * height * width, out_channels)
        out = out.contiguous()
        out = out.view(batch_size, depth, height, width, out_channels)

        # Launch max pooling kernel
        grid = (1, 1, 1)
        block = (1, 1, 1)
        model_new.max_pool3d_kernel(
            in=out, out=out,
            kernel_size=self.maxpool_kernel_size,
            batch_size=batch_size, depth=depth, height=height, width=width,
            grid=grid, block=block, stream=torch.cuda.current_stream()
        )

        # Global average pooling
        out = out.contiguous()
        out = out.view(batch_size, depth * height * width, out_channels)
        out = out.mean(dim=1, keepdim=True)
        out = out.contiguous()
        out = out.view(batch_size, 1, 1, 1, out_channels)

        # Clamp
        out = out.contiguous()
        out = out.view(batch_size, out_channels)
        out = out.contiguous()
        out = out.view(batch_size, 1, 1, 1, out_channels)

        # Launch clamp kernel
        grid = (1, 1, 1)
        block = (1, 1, 1)
        model_new.clamp_kernel(
            in=out, out=out,
            clamp_min=self.clamp_min, clamp_max=self.clamp_max,
            batch_size=batch_size, depth=1, height=1, width=1,
            grid=grid, block=block, stream=torch.cuda.current_stream()
        )

        return out