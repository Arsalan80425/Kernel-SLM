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
    batch_size, in_depth, in_height, in_width,
    out_depth, out_height, out_width,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    dtype: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < out_depth * out_height * out_width

    # Compute the position in the input
    input_offset = tl.arange(0, BLOCK_SIZE)
    input_offset = input_offset + tl.arange(0, GROUP_SIZE) * in_channels
    input_offset = input_offset + tl.arange(0, out_channels) * in_channels * out_depth * out_height * out_width
    input_offset = input_offset + tl.arange(0, out_depth) * out_height * out_width
    input_offset = input_offset + tl.arange(0, out_height) * out_width
    input_offset = input_offset + tl.arange(0, out_width)

    # Load input
    input_vals = tl.load(input_ptr + input_offset, mask=mask, other=0.0)
    input_vals = input_vals.to(tl.float32)

    # Compute the output
    output_vals = tl.sum(input_vals, axis=0)
    output_vals = output_vals.to(dtype)

    # Store output
    tl.store(output_ptr + offset, output_vals, mask=mask)

# Triton kernel for group normalization
@triton.jit
def group_norm_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, num_groups,
    batch_size, in_depth, in_height, in_width,
    GROUP_SIZE: tl.constexpr,
    dtype: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * GROUP_SIZE + tl.arange(0, GROUP_SIZE)
    mask = offset < in_depth * in_height * in_width

    # Compute the position in the input
    input_offset = tl.arange(0, GROUP_SIZE)
    input_offset = input_offset + tl.arange(0, out_channels) * in_depth * in_height * in_width
    input_offset = input_offset + tl.arange(0, batch_size) * out_channels * in_depth * in_height * in_width

    # Load input
    input_vals = tl.load(input_ptr + input_offset, mask=mask, other=0.0)
    input_vals = input_vals.to(tl.float32)

    # Compute mean and variance
    mean = tl.sum(input_vals, axis=0) / (in_depth * in_height * in_width)
    var = tl.sum((input_vals - mean) ** 2, axis=0) / (in_depth * in_height * in_width)

    # Normalize
    output_vals = (input_vals - mean) / tl.sqrt(var + 1e-5)
    output_vals = output_vals.to(dtype)

    # Store output
    tl.store(output_ptr + offset, output_vals, mask=mask)

# Triton kernel for mean across dimensions
@triton.jit
def mean_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, num_groups,
    batch_size, in_depth, in_height, in_width,
    GROUP_SIZE: tl.constexpr,
    dtype: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * GROUP_SIZE + tl.arange(0, GROUP_SIZE)
    mask = offset < batch_size

    # Compute the position in the input
    input_offset = tl.arange(0, GROUP_SIZE)
    input_offset = input_offset + tl.arange(0, in_depth * in_height * in_width) * out_channels
    input_offset = input_offset + tl.arange(0, batch_size) * in_channels * in_depth * in_height * in_width

    # Load input
    input_vals = tl.load(input_ptr + input_offset, mask=mask, other=0.0)
    input_vals = input_vals.to(tl.float32)

    # Compute mean
    mean = tl.sum(input_vals, axis=0) / (in_depth * in_height * in_width)
    mean = mean.to(dtype)

    # Store output
    tl.store(output_ptr + offset, mean, mask=mask)

# Custom CUDA C++ kernel for 3D convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void conv3d_kernel(
    const half* input, half* output,
    int in_channels, int out_channels, int kernel_size,
    int stride, int dilation, int padding,
    int batch_size, int in_depth, int in_height, int in_width,
    int out_depth, int out_height, int out_width
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= out_depth * out_height * out_width) return;

    int out_z = idx / (out_height * out_width);
    int out_y = (idx % (out_height * out_width)) / out_width;
    int out_x = idx % out_width;

    int in_z_start = out_z * stride - padding;
    int in_y_start = out_y * stride - padding;
    int in_x_start = out_x * stride - padding;

    int in_z_end = in_z_start + kernel_size;
    int in_y_end = in_y_start + kernel_size;
    int in_x_end = in_x_start + kernel_size;

    int in_z = in_z_start;
    while (in_z < in_z_end && in_z < in_depth) {
        int in_y = in_y_start;
        while (in_y < in_y_end && in_y < in_height) {
            int in_x = in_x_start;
            while (in_x < in_x_end && in_x < in_width) {
                int in_idx = in_z * in_height * in_width + in_y * in_width + in_x;
                int out_idx = idx;
                int ch_idx = 0;
                while (ch_idx < out_channels) {
                    int in_ch_idx = ch_idx % in_channels;
                    int out_ch_idx = ch_idx / in_channels;
                    int out_idx_ch = out_idx + out_channels * in_ch_idx;
                    output[out_idx_ch] = input[in_idx + out_ch_idx * in_depth * in_height * in_width];
                    ch_idx++;
                }
                in_x++;
            }
            in_y++;
        }
        in_z++;
    }
}
"""

# Custom CUDA C++ kernel for group normalization
cpp_sources += """
__global__ void group_norm_kernel(
    const half* input, half* output,
    int in_channels, int out_channels, int num_groups,
    int batch_size, int in_depth, int in_height, int in_width
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= in_depth * in_height * in_width) return;

    int in_z = idx / (in_height * in_width);
    int in_y = (idx % (in_height * in_width)) / in_width;
    int in_x = idx % in_width;

    int group_id = (in_z * in_height * in_width + in_y * in_width + in_x) / (in_depth * in_height * in_width);
    int group_offset = group_id * in_depth * in_height * in_width;

    int in_idx = group_offset + in_z * in_height * in_width + in_y * in_width + in_x;
    int out_idx = in_idx;

    int ch_idx = 0;
    while (ch_idx < out_channels) {
        int in_ch_idx = ch_idx % in_channels;
        int out_ch_idx = ch_idx / in_channels;
        int out_idx_ch = out_idx + out_channels * in_ch_idx;
        output[out_idx_ch] = input[in_idx + out_ch_idx * in_depth * in_height * in_width];
        ch_idx++;
    }
}
"""

# Custom CUDA C++ kernel for mean across dimensions
cpp_sources += """
__global__ void mean_kernel(
    const half* input, half* output,
    int in_channels, int out_channels, int num_groups,
    int batch_size, int in_depth, int in_height, int in_width
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= batch_size) return;

    int batch_idx = idx;
    int in_idx = batch_idx * in_channels * in_depth * in_height * in_width;
    int out_idx = idx;

    int ch_idx = 0;
    while (ch_idx < out_channels) {
        int in_ch_idx = ch_idx % in_channels;
        int out_ch_idx = ch_idx / in_channels;
        int out_idx_ch = out_idx + out_channels * in_ch_idx;
        output[out_idx_ch] = input[in_idx + out_ch_idx * in_depth * in_height * in_width];
        ch_idx++;
    }
}
"""

# Load the CUDA C++ kernels
model_new = load_inline(
    name="model_new",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=[
        "conv3d_kernel",
        "group_norm_kernel",
        "mean_kernel"
    ],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.num_groups = num_groups

    def forward(self, x):
        # 3D Convolution
        batch_size, in_channels, D, H, W = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = 1
        dilation = 1
        padding = (kernel_size - 1) // 2

        # Compute output dimensions
        out_depth = (D + 2 * padding - kernel_size) // stride + 1
        out_height = (H + 2 * padding - kernel_size) // stride + 1
        out_width = (W + 2 * padding - kernel_size) // stride + 1

        # Allocate output
        output = torch.empty(batch_size, out_channels, out_depth, out_height, out_width, dtype=x.dtype, device=x.device)

        # Launch 3D convolution kernel
        grid = (out_depth * out_height * out_width + 255) // 256
        model_new.conv3d_kernel[grid, 256](
            x.data_ptr(), output.data_ptr(),
            in_channels, out_channels, kernel_size,
            stride, dilation, padding,
            batch_size, D, H, W,
            out_depth, out_height, out_width,
            256, 1, x.dtype
        )

        # Group Normalization
        output = output.view(batch_size * out_channels, 1, D, H, W)
        output = output.to(torch.float32)
        output = output.view(batch_size, out_channels, D, H, W)

        # Allocate group normalization output
        group_norm_output = torch.empty_like(output)

        # Launch group normalization kernel
        grid = (D * H * W + 255) // 256
        model_new.group_norm_kernel[grid, 256](
            output.data_ptr(), group_norm_output.data_ptr(),
            in_channels, out_channels, self.num_groups,
            batch_size, D, H, W,
            256, x.dtype
        )

        # Mean across all dimensions except batch
        group_norm_output = group_norm_output.view(batch_size, out_channels, D * H * W)
        group_norm_output = group_norm_output.to(torch.float32)
        group_norm_output = group_norm_output.view(batch_size, out_channels, D, H, W)

        # Allocate mean output
        mean_output = torch.empty(batch_size, 1, dtype=x.dtype, device=x.device)

        # Launch mean kernel
        grid = (batch_size + 255) // 256
        model_new.mean_kernel[grid, 256](
            group_norm_output.data_ptr(), mean_output.data_ptr(),
            in_channels, out_channels, self.num_groups,
            batch_size, D, H, W,
            256, x.dtype
        )

        return mean_output