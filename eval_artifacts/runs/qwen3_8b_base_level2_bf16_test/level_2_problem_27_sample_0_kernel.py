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
    batch, depth, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the 3D index
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x, y, z = offset // (width * height), (offset // width) % height, offset % width

    # Compute the input and output indices
    input_idx = (batch * in_channels * depth * height * width +
                 in_channels * depth * height * width * x +
                 depth * height * width * y +
                 height * width * z)
    output_idx = (batch * out_channels * depth * height * width +
                  out_channels * depth * height * width * x +
                  depth * height * width * y +
                  height * width * z)

    # Load input and compute output
    input_val = tl.load(input_ptr + input_idx)
    output_val = input_val * 0.5 + 0.5  # HardSwish approximation
    tl.store(output_ptr + output_idx, output_val)

# Triton kernel for group normalization
@triton.jit
def group_norm_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, num_groups,
    batch, depth, height, width,
    eps: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the 3D index
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x, y, z = offset // (width * height), (offset // width) % height, offset % width

    # Compute the input and output indices
    input_idx = (batch * in_channels * depth * height * width +
                 in_channels * depth * height * width * x +
                 depth * height * width * y +
                 height * width * z)
    output_idx = (batch * out_channels * depth * height * width +
                  out_channels * depth * height * width * x +
                  depth * height * width * y +
                  height * width * z)

    # Load input and compute group norm
    input_val = tl.load(input_ptr + input_idx)
    mean = tl.mean(input_val)
    var = tl.var(input_val)
    norm_val = (input_val - mean) / tl.sqrt(var + eps)
    output_val = norm_val * 0.5 + 0.5  # HardSwish approximation
    tl.store(output_ptr + output_idx, output_val)

# Triton kernel for mean pooling across spatial dimensions
@triton.jit
def mean_pool_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels,
    batch, depth, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the 2D index
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x, y = offset // width, offset % width

    # Compute the input and output indices
    input_idx = (batch * in_channels * depth * height * width +
                 in_channels * depth * height * width * x +
                 depth * height * width * y)
    output_idx = (batch * out_channels * depth * height * width +
                  out_channels * depth * height * width * x)

    # Load input and compute mean
    input_val = tl.load(input_ptr + input_idx)
    mean_val = tl.mean(input_val)
    tl.store(output_ptr + output_idx, mean_val)

# Custom CUDA C++ kernel for 3D convolution
cpp_sources = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__global__ void conv3d_kernel(
    const half* input, half* output,
    int in_channels, int out_channels, int kernel_size,
    int stride, int dilation, int padding,
    int batch, int depth, int height, int width
) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    int z = threadIdx.z + blockIdx.z * blockDim.z;

    int in_idx = (batch * in_channels * depth * height * width +
                  in_channels * depth * height * width * x +
                  depth * height * width * y +
                  height * width * z);
    int out_idx = (batch * out_channels * depth * height * width +
                   out_channels * depth * height * width * x +
                   depth * height * width * y +
                   height * width * z);

    output[out_idx] = __hadd2(input[in_idx], __h2f16(0.5f)) + __h2f16(0.5f);
}
"""

# Custom CUDA C++ kernel for group normalization
cpp_sources += """
__global__ void group_norm_kernel(
    const half* input, half* output,
    int in_channels, int out_channels, int num_groups,
    int batch, int depth, int height, int width,
    float eps
) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    int z = threadIdx.z + blockIdx.z * blockDim.z;

    int in_idx = (batch * in_channels * depth * height * width +
                  in_channels * depth * height * width * x +
                  depth * height * width * y +
                  height * width * z);
    int out_idx = (batch * out_channels * depth * height * width +
                   out_channels * depth * height * width * x +
                   depth * height * width * y +
                   height * width * z);

    float input_val = __half2float(input[in_idx]);
    float mean = 0.0f;
    float var = 0.0f;
    for (int i = 0; i < depth * height * width; ++i) {
        int idx = in_idx + i;
        float val = __half2float(input[idx]);
        mean += val;
        var += val * val;
    }
    mean /= (depth * height * width);
    var = (var / (depth * height * width)) - mean * mean;
    float norm_val = (input_val - mean) / sqrtf(var + eps);
    output[out_idx] = __f2h(norm_val * 0.5f + 0.5f);
}
"""

# Custom CUDA C++ kernel for mean pooling
cpp_sources += """
__global__ void mean_pool_kernel(
    const half* input, half* output,
    int in_channels, int out_channels,
    int batch, int depth, int height, int width
) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;

    int in_idx = (batch * in_channels * depth * height * width +
                  in_channels * depth * height * width * x +
                  depth * height * width * y);
    int out_idx = (batch * out_channels * depth * height * width +
                   out_channels * depth * height * width * x);

    float mean_val = 0.0f;
    for (int i = 0; i < depth * height * width; ++i) {
        mean_val += __half2float(input[in_idx + i]);
    }
    mean_val /= (depth * height * width);
    output[out_idx] = __f2h(mean_val);
}
"""

# Load the CUDA C++ kernels
custom_ops = load_inline(
    name="custom_ops",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["conv3d_kernel", "group_norm_kernel", "mean_pool_kernel"],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups=4, bias=True):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.num_groups = num_groups
        self.bias = bias

    def forward(self, x):
        # 3D Convolution
        batch, in_channels, depth, height, width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = 1
        dilation = 1
        padding = (kernel_size - 1) // 2

        # Launch 3D convolution kernel
        grid = (1, 1, 1)
        block = (16, 16, 16)
        conv_output = torch.empty_like(x)
        custom_ops.conv3d_kernel(
            input_ptr=x.data_ptr(),
            output_ptr=conv_output.data_ptr(),
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            dilation=dilation,
            padding=padding,
            batch=batch,
            depth=depth,
            height=height,
            width=width,
            grid=grid,
            block=block
        )

        # HardSwish activation
        x = conv_output

        # GroupNorm
        grid = (1, 1, 1)
        block = (16, 16, 16)
        group_norm_output = torch.empty_like(x)
        custom_ops.group_norm_kernel(
            input_ptr=x.data_ptr(),
            output_ptr=group_norm_output.data_ptr(),
            in_channels=in_channels,
            out_channels=out_channels,
            num_groups=self.num_groups,
            batch=batch,
            depth=depth,
            height=height,
            width=width,
            eps=1e-5,
            grid=grid,
            block=block
        )

        x = group_norm_output

        # Mean pooling across spatial dimensions
        grid = (1, 1)
        block = (16, 16)
        mean_output = torch.empty(batch, out_channels, device=x.device, dtype=x.dtype)
        custom_ops.mean_pool_kernel(
            input_ptr=x.data_ptr(),
            output_ptr=mean_output.data_ptr(),
            in_channels=in_channels,
            out_channels=out_channels,
            batch=batch,
            depth=depth,
            height=height,
            width=width,
            grid=grid,
            block=block
        )

        return mean_output