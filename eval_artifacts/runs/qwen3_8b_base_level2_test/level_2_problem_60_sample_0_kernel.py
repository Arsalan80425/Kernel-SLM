import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 3D transposed convolution
@triton.jit
def triton_conv_transpose3d_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, kernel_size, stride, padding,
    batch_size, depth, height, width,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    o_idx = offset

    # Compute the input indices
    o_depth = o_idx // (height * width)
    o_idx = o_idx % (height * width)
    o_height = o_idx // width
    o_width = o_idx % width

    # Compute the input indices for each output position
    input_depth = o_depth + padding
    input_height = o_height + padding
    input_width = o_width + padding

    # Iterate over the kernel
    for k_depth in range(kernel_size):
        for k_height in range(kernel_size):
            for k_width in range(kernel_size):
                input_depth += k_depth
                input_height += k_height
                input_width += k_width

                # Compute the input index
                input_idx = (input_depth * height * width + input_height * width + input_width) * in_channels + tl.arange(0, GROUP_SIZE)
                input_val = tl.load(input_ptr + input_idx, mask=input_idx < in_channels * depth * height * width * batch_size, other=0.0)

                # Accumulate the result
                output_val = tl.load(output_ptr + o_idx, other=0.0)
                output_val += input_val
                tl.store(output_ptr + o_idx, output_val)

    # Apply Swish activation
    output_val = output_val * tl.sigmoid(output_val)
    tl.store(output_ptr + o_idx, output_val)

# Triton kernel for group normalization
@triton.jit
def triton_group_norm_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, kernel_size, stride, padding,
    batch_size, depth, height, width,
    eps,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    o_idx = offset

    # Compute the input indices
    o_depth = o_idx // (height * width)
    o_idx = o_idx % (height * width)
    o_height = o_idx // width
    o_width = o_idx % width

    # Compute the input indices for each output position
    input_depth = o_depth + padding
    input_height = o_height + padding
    input_width = o_width + padding

    # Iterate over the kernel
    for k_depth in range(kernel_size):
        for k_height in range(kernel_size):
            for k_width in range(kernel_size):
                input_depth += k_depth
                input_height += k_height
                input_width += k_width

                # Compute the input index
                input_idx = (input_depth * height * width + input_height * width + input_width) * in_channels + tl.arange(0, GROUP_SIZE)
                input_val = tl.load(input_ptr + input_idx, mask=input_idx < in_channels * depth * height * width * batch_size, other=0.0)

                # Accumulate the result
                output_val = tl.load(output_ptr + o_idx, other=0.0)
                output_val += input_val
                tl.store(output_ptr + o_idx, output_val)

    # Apply group normalization
    mean = tl.mean(output_val)
    var = tl.var(output_val, mean=mean, eps=eps)
    inv_std = 1.0 / tl.sqrt(var)
    output_val = (output_val - mean) * inv_std
    tl.store(output_ptr + o_idx, output_val)

# Triton kernel for HardSwish activation
@triton.jit
def triton_hardswish_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, kernel_size, stride, padding,
    batch_size, depth, height, width,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    o_idx = offset

    # Compute the input indices
    o_depth = o_idx // (height * width)
    o_idx = o_idx % (height * width)
    o_height = o_idx // width
    o_width = o_idx % width

    # Compute the input indices for each output position
    input_depth = o_depth + padding
    input_height = o_height + padding
    input_width = o_width + padding

    # Iterate over the kernel
    for k_depth in range(kernel_size):
        for k_height in range(kernel_size):
            for k_width in range(kernel_size):
                input_depth += k_depth
                input_height += k_height
                input_width += k_width

                # Compute the input index
                input_idx = (input_depth * height * width + input_height * width + input_width) * in_channels + tl.arange(0, GROUP_SIZE)
                input_val = tl.load(input_ptr + input_idx, mask=input_idx < in_channels * depth * height * width * batch_size, other=0.0)

                # Accumulate the result
                output_val = tl.load(output_ptr + o_idx, other=0.0)
                output_val += input_val
                tl.store(output_ptr + o_idx, output_val)

    # Apply HardSwish activation
    output_val = output_val * (output_val + 3.0) / 6.0
    tl.store(output_ptr + o_idx, output_val)

# Custom CUDA C++ kernel for 3D transposed convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <math_constants.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    float* output,
    int in_channels, int out_channels, int kernel_size, int stride, int padding,
    int batch_size, int depth, int height, int width,
    int block_size, int group_size
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= block_size) return;

    int o_depth = idx / (height * width);
    int o_idx = idx % (height * width);
    int o_height = o_idx / width;
    int o_width = o_idx % width;

    int input_depth = o_depth + padding;
    int input_height = o_height + padding;
    int input_width = o_width + padding;

    float val = 0.0f;
    for (int k_depth = 0; k_depth < kernel_size; ++k_depth) {
        for (int k_height = 0; k_height < kernel_size; ++k_height) {
            for (int k_width = 0; k_width < kernel_size; ++k_width) {
                input_depth += k_depth;
                input_height += k_height;
                input_width += k_width;

                int input_idx = (input_depth * height * width + input_height * width + input_width) * in_channels + threadIdx.y;
                if (input_idx < in_channels * depth * height * width * batch_size) {
                    val += input[input_idx];
                }
            }
        }
    }

    output[idx] = val * (1.0f / (float)kernel_size * kernel_size * kernel_size);
}
"""

# Custom CUDA C++ kernel for group normalization
cpp_sources += """
__global__ void group_norm_kernel(
    const float* input,
    float* output,
    int in_channels, int out_channels, int kernel_size, int stride, int padding,
    int batch_size, int depth, int height, int width,
    float eps,
    int block_size, int group_size
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= block_size) return;

    int o_depth = idx / (height * width);
    int o_idx = idx % (height * width);
    int o_height = o_idx / width;
    int o_width = o_idx % width;

    int input_depth = o_depth + padding;
    int input_height = o_height + padding;
    int input_width = o_width + padding;

    float val = 0.0f;
    for (int k_depth = 0; k_depth < kernel_size; ++k_depth) {
        for (int k_height = 0; k_height < kernel_size; ++k_height) {
            for (int k_width = 0; k_width < kernel_size; ++k_width) {
                input_depth += k_depth;
                input_height += k_height;
                input_width += k_width;

                int input_idx = (input_depth * height * width + input_height * width + input_width) * in_channels + threadIdx.y;
                if (input_idx < in_channels * depth * height * width * batch_size) {
                    val += input[input_idx];
                }
            }
        }
    }

    float mean = val / (float)kernel_size * kernel_size * kernel_size;
    float var = 0.0f;
    for (int k_depth = 0; k_depth < kernel_size; ++k_depth) {
        for (int k_height = 0; k_height < kernel_size; ++k_height) {
            for (int k_width = 0; k_width < kernel_size; ++k_width) {
                input_depth += k_depth;
                input_height += k_height;
                input_width += k_width;

                int input_idx = (input_depth * height * width + input_height * width + input_width) * in_channels + threadIdx.y;
                if (input_idx < in_channels * depth * height * width * batch_size) {
                    float diff = input[input_idx] - mean;
                    var += diff * diff;
                }
            }
        }
    }

    var /= (float)kernel_size * kernel_size * kernel_size;
    var += eps;
    float inv_std = 1.0f / sqrtf(var);
    output[idx] = (input[idx] - mean) * inv_std;
}
"""

# Custom CUDA C++ kernel for HardSwish activation
cpp_sources += """
__global__ void hardswish_kernel(
    const float* input,
    float* output,
    int in_channels, int out_channels, int kernel_size, int stride, int padding,
    int batch_size, int depth, int height, int width,
    int block_size, int group_size
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= block_size) return;

    int o_depth = idx / (height * width);
    int o_idx = idx % (height * width);
    int o_height = o_idx / width;
    int o_width = o_idx % width;

    int input_depth = o_depth + padding;
    int input_height = o_height + padding;
    int input_width = o_width + padding;

    float val = 0.0f;
    for (int k_depth = 0; k_depth < kernel_size; ++k_depth) {
        for (int k_height = 0; k_height < kernel_size; ++k_height) {
            for (int k_width = 0; k_width < kernel_size; ++k_width) {
                input_depth += k_depth;
                input_height += k_height;
                input_width += k_width;

                int input_idx = (input_depth * height * width + input_height * width + input_width) * in_channels + threadIdx.y;
                if (input_idx < in_channels * depth * height * width * batch_size) {
                    val += input[input_idx];
                }
            }
        }
    }

    float mean = val / (float)kernel_size * kernel_size * kernel_size;
    float var = 0.0f;
    for (int k_depth = 0; k_depth < kernel_size; ++k_depth) {
        for (int k_height = 0; k_height < kernel_size; ++k_height) {
            for (int k_width = 0; k_width < kernel_size; ++k_width) {
                input_depth += k_depth;
                input_height += k_height;
                input_width += k_width;

                int input_idx = (input_depth * height * width + input_height * width + input_width) * in_channels + threadIdx.y;
                if (input_idx < in_channels * depth * height * width * batch_size) {
                    float diff = input[input_idx] - mean;
                    var += diff * diff;
                }
            }
        }
    }

    var /= (float)kernel_size * kernel_size * kernel_size;
    var += eps;
    float inv_std = 1.0f / sqrtf(var);
    output[idx] = (input[idx] - mean) * inv_std;
}
"""

# Load the CUDA C++ kernels
conv_transpose_kernel = load_inline(
    name="conv_transpose_kernel",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["conv_transpose3d_kernel", "group_norm_kernel", "hardswish_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, groups, eps, bias=True):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.groups = groups
        self.eps = eps

    def forward(self, x):
        # 3D Transposed Convolution
        batch_size, in_channels, depth, height, width = x.shape
        out_depth = (depth - 1) * self.stride + self.kernel_size
        out_height = (height - 1) * self.stride + self.kernel_size
        out_width = (width - 1) * self.stride + self.kernel_size

        output = torch.empty(batch_size, self.out_channels, out_depth, out_height, out_width, device=x.device, dtype=x.dtype)

        # Launch 3D transposed convolution kernel
        block_size = 1024
        grid_size = (block_size + output.numel() - 1) // block_size
        conv_transpose_kernel.launch(
            grid=(grid_size, 1, 1),
            block=(block_size, self.groups, 1),
            args=[
                x.data_ptr(),
                output.data_ptr(),
                self.in_channels,
                self.out_channels,
                self.kernel_size,
                self.stride,
                self.padding,
                batch_size,
                depth,
                height,
                width,
                block_size,
                self.groups
            ]
        )

        # Group Normalization
        output = output.contiguous()
        group_norm_output = torch.empty_like(output)
        block_size = 1024
        grid_size = (block_size + output.numel() - 1) // block_size
        conv_transpose_kernel.launch(
            grid=(grid_size, 1, 1),
            block=(block_size, self.groups, 1),
            args=[
                output.data_ptr(),
                group_norm_output.data_ptr(),
                self.in_channels,
                self.out_channels,
                self.kernel_size,
                self.stride,
                self.padding,
                batch_size,
                depth,
                height,
                width,
                self.eps,
                block_size,
                self.groups
            ]
        )

        # HardSwish activation
        hardswish_output = torch.empty_like(group_norm_output)
        block_size = 1024
        grid_size = (block_size + group_norm_output.numel() - 1) // block_size
        conv_transpose_kernel.launch(
            grid=(grid_size, 1, 1),
            block=(block_size, self.groups, 1),
            args=[
                group_norm_output.data_ptr(),
                hardswish_output.data_ptr(),
                self.in_channels,
                self.out_channels,
                self.kernel_size,
                self.stride,
                self.padding,
                batch_size,
                depth,
                height,
                width,
                block_size,
                self.groups
            ]
        )

        return hardswish_output