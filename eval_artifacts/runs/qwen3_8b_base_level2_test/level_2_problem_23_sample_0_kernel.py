import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 3D convolution
@triton.jit
def triton_conv3d_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, kernel_size,
    stride_d, stride_h, stride_w,
    padding_d, padding_h, padding_w,
    batch_size, D, H, W,
    num_blocks, block_size,
    group_size,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    THREADS_PER_BLOCK: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    o_d = offset // (H * W * out_channels)
    o_h = (offset // (W * out_channels)) % H
    o_w = (offset // out_channels) % W
    o_c = offset % out_channels

    # Compute the input indices
    i_d = o_d * stride_d - padding_d
    i_h = o_h * stride_h - padding_h
    i_w = o_w * stride_w - padding_w

    # Initialize output
    output = tl.zeros([BLOCK_SIZE], dtype=tl.float32)

    # Iterate over input channels
    for i_c in range(in_channels):
        # Compute input offset
        i_offset = i_c * D * H * W
        i_d_start = i_d
        i_h_start = i_h
        i_w_start = i_w

        # Iterate over kernel dimensions
        for kd in range(kernel_size):
            for kh in range(kernel_size):
                for kw in range(kernel_size):
                    i_d_idx = i_d_start + kd
                    i_h_idx = i_h_start + kh
                    i_w_idx = i_w_start + kw

                    # Check if indices are within bounds
                    if (i_d_idx < 0 or i_d_idx >= D or
                        i_h_idx < 0 or i_h_idx >= H or
                        i_w_idx < 0 or i_w_idx >= W):
                        continue

                    # Compute input index
                    i_idx = i_offset + i_d_idx * H * W + i_h_idx * W + i_w_idx

                    # Load input value
                    val = tl.load(input_ptr + i_idx, eviction_policy=tl.EvictionPolicy.SYNC)

                    # Accumulate into output
                    output[offset] += val

    # Store output
    tl.store(output_ptr + offset, output[offset], eviction_policy=tl.EvictionPolicy.SYNC)

# Triton kernel for Group Normalization
@triton.jit
def triton_group_norm_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, num_groups,
    group_size,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    o_c = offset % out_channels
    o_g = offset // out_channels

    # Compute the input indices
    i_c = o_c
    i_g = o_g
    i_offset = i_g * group_size * in_channels

    # Initialize mean and variance
    mean = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    var = tl.zeros([BLOCK_SIZE], dtype=tl.float32)

    # Iterate over input channels
    for i_c in range(in_channels):
        # Compute input offset
        i_offset = i_g * group_size * in_channels + i_c

        # Load input value
        val = tl.load(input_ptr + i_offset, eviction_policy=tl.EvictionPolicy.SYNC)

        # Accumulate mean and variance
        mean[offset] += val
        var[offset] += val * val

    # Compute mean and variance
    mean = mean / BLOCK_SIZE
    var = var / BLOCK_SIZE - mean * mean

    # Normalize
    output = (input_ptr + offset) - mean
    output = output / tl.sqrt(var + 1e-5)

    # Store output
    tl.store(output_ptr + offset, output, eviction_policy=tl.EvictionPolicy.SYNC)

# Triton kernel for mean across dimensions
@triton.jit
def triton_mean_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, num_groups,
    group_size,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    o_c = offset % out_channels
    o_g = offset // out_channels

    # Compute the input indices
    i_c = o_c
    i_g = o_g
    i_offset = i_g * group_size * in_channels

    # Initialize mean
    mean = tl.zeros([BLOCK_SIZE], dtype=tl.float32)

    # Iterate over input channels
    for i_c in range(in_channels):
        # Compute input offset
        i_offset = i_g * group_size * in_channels + i_c

        # Load input value
        val = tl.load(input_ptr + i_offset, eviction_policy=tl.EvictionPolicy.SYNC)

        # Accumulate mean
        mean[offset] += val

    # Compute mean
    mean = mean / (in_channels * group_size)

    # Store output
    tl.store(output_ptr + offset, mean, eviction_policy=tl.EvictionPolicy.SYNC)

# Custom CUDA C++ kernel for 3D convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <stdio.h>

__global__ void conv3d_kernel(
    const float* input,
    float* output,
    int in_channels, int out_channels, int kernel_size,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int batch_size, int D, int H, int W,
    int num_blocks, int block_size,
    int group_size
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    if (pid >= num_blocks * block_size) return;

    int offset = pid * block_size + threadIdx.x;
    int o_d = offset / (H * W * out_channels);
    int o_h = (offset / (W * out_channels)) % H;
    int o_w = (offset / out_channels) % W;
    int o_c = offset % out_channels;

    int i_d = o_d * stride_d - padding_d;
    int i_h = o_h * stride_h - padding_h;
    int i_w = o_w * stride_w - padding_w;

    float val = 0.0f;
    for (int i_c = 0; i_c < in_channels; ++i_c) {
        int i_d_start = i_d;
        int i_h_start = i_h;
        int i_w_start = i_w;

        for (int kd = 0; kd < kernel_size; ++kd) {
            for (int kh = 0; kh < kernel_size; ++kh) {
                for (int kw = 0; kw < kernel_size; ++kw) {
                    int i_d_idx = i_d_start + kd;
                    int i_h_idx = i_h_start + kh;
                    int i_w_idx = i_w_start + kw;

                    if (i_d_idx < 0 || i_d_idx >= D || i_h_idx < 0 || i_h_idx >= H || i_w_idx < 0 || i_w_idx >= W) {
                        continue;
                    }

                    int i_idx = i_c * D * H * W + i_d_idx * H * W + i_h_idx * W + i_w_idx;
                    val += input[i_idx];
                }
            }
        }
    }

    output[offset] = val;
}
"""

# Custom CUDA C++ kernel for Group Normalization
cpp_sources += """
__global__ void group_norm_kernel(
    const float* input,
    float* output,
    int in_channels, int out_channels, int num_groups,
    int group_size
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    if (pid >= out_channels * group_size) return;

    int offset = pid * group_size + threadIdx.x;
    int o_c = offset % out_channels;
    int o_g = offset / out_channels;

    float mean = 0.0f;
    float var = 0.0f;

    for (int i_c = 0; i_c < in_channels; ++i_c) {
        int i_offset = o_g * group_size * in_channels + i_c;
        float val = input[i_offset];
        mean += val;
        var += val * val;
    }

    mean /= (in_channels * group_size);
    var /= (in_channels * group_size) - mean * mean;

    float val = input[offset] - mean;
    val /= sqrtf(var + 1e-5);

    output[offset] = val;
}
"""

# Custom CUDA C++ kernel for mean across dimensions
cpp_sources += """
__global__ void mean_kernel(
    const float* input,
    float* output,
    int in_channels, int out_channels, int num_groups,
    int group_size
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    if (pid >= out_channels * group_size) return;

    int offset = pid * group_size + threadIdx.x;
    int o_c = offset % out_channels;
    int o_g = offset / out_channels;

    float mean = 0.0f;

    for (int i_c = 0; i_c < in_channels; ++i_c) {
        int i_offset = o_g * group_size * in_channels + i_c;
        mean += input[i_offset];
    }

    mean /= (in_channels * group_size);

    output[offset] = mean;
}
"""

# Load the CUDA C++ kernels
custom_ops = load_inline(
    name="custom_ops",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=[
        "conv3d_kernel",
        "group_norm_kernel",
        "mean_kernel"
    ],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.num_groups = num_groups
        self.group_size = out_channels // num_groups

    def forward(self, x):
        # 3D Convolution
        batch_size, in_channels, D, H, W = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride_d = stride_h = stride_w = 1
        padding_d = padding_h = padding_w = (kernel_size - 1) // 2

        # Compute grid dimensions
        block_size = 1024
        num_blocks = (batch_size * out_channels * H * W + block_size - 1) // block_size

        # Launch 3D Convolution kernel
        output = torch.empty((batch_size * out_channels * H * W), dtype=x.dtype, device=x.device)
        custom_ops.conv3d_kernel(
            input=x,
            output=output,
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_size=self.kernel_size,
            stride_d=1,
            stride_h=1,
            stride_w=1,
            padding_d=padding_d,
            padding_h=padding_h,
            padding_w=padding_w,
            batch_size=batch_size,
            D=D,
            H=H,
            W=W,
            num_blocks=num_blocks,
            block_size=block_size,
            group_size=self.group_size,
            grid=(num_blocks, 1, 1),
            block=(block_size, 1, 1)
        )

        # Group Normalization
        output = output.view(batch_size, out_channels, H, W)
        output = output.contiguous()
        output = output.view(batch_size * out_channels * H * W)
        custom_ops.group_norm_kernel(
            input=output,
            output=output,
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            num_groups=self.num_groups,
            group_size=self.group_size,
            grid=(out_channels * self.group_size, 1, 1),
            block=(self.group_size, 1, 1)
        )

        # Mean across all dimensions except batch
        output = output.view(batch_size, out_channels, H, W)
        output = output.contiguous()
        output = output.view(batch_size * out_channels * H * W)
        custom_ops.mean_kernel(
            input=output,
            output=output,
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            num_groups=self.num_groups,
            group_size=self.group_size,
            grid=(out_channels * self.group_size, 1, 1),
            block=(self.group_size, 1, 1)
        )

        # Reshape to (batch_size, 1)
        output = output.view(batch_size, 1)
        return output