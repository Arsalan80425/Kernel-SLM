import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 3D convolution
@triton.jit
def triton_conv3d_kernel(
    input_ptr, weight_ptr, output_ptr,
    input_shape, weight_shape, output_shape,
    stride_d, stride_h, stride_w,
    padding_d, padding_h, padding_w,
    dilation_d, dilation_h, dilation_w,
    num_channels, kernel_d, kernel_h, kernel_w,
    group, num_groups, num_output_channels,
    BLOCK_SIZE: tl.constexpr,
    num_warps: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    output_idx = offset

    # Compute the corresponding input indices
    input_idx = output_idx
    input_idx = input_idx // (num_output_channels * kernel_d * kernel_h * kernel_w)
    input_idx = input_idx * num_output_channels + tl.arange(0, BLOCK_SIZE)
    input_idx = input_idx + (output_idx % (num_output_channels * kernel_d * kernel_h * kernel_w)) // num_output_channels

    # Load input and weight
    input_val = tl.load(input_ptr + input_idx, mask=offset < input_shape)
    weight_val = tl.load(weight_ptr + input_idx, mask=offset < weight_shape)

    # Compute output
    output_val = input_val * weight_val

    # Store output
    tl.store(output_ptr + output_idx, output_val)

# Triton kernel for instance normalization
@triton.jit
def triton_instance_norm_kernel(
    input_ptr, mean_ptr, var_ptr, output_ptr,
    input_shape, mean_shape, var_shape, output_shape,
    num_channels, eps,
    BLOCK_SIZE: tl.constexpr,
    num_warps: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    output_idx = offset

    # Compute the corresponding input indices
    input_idx = output_idx
    input_idx = input_idx // num_channels + tl.arange(0, BLOCK_SIZE) * num_channels
    input_idx = input_idx + (output_idx % num_channels)

    # Load input, mean, and variance
    input_val = tl.load(input_ptr + input_idx, mask=offset < input_shape)
    mean_val = tl.load(mean_ptr + output_idx, mask=offset < mean_shape)
    var_val = tl.load(var_ptr + output_idx, mask=offset < var_shape)

    # Compute normalized value
    norm_val = (input_val - mean_val) / tl.sqrt(var_val + eps)

    # Store output
    tl.store(output_ptr + output_idx, norm_val)

# Triton kernel for clamp
@triton.jit
def triton_clamp_kernel(
    input_ptr, output_ptr,
    input_shape, output_shape,
    clamp_min, clamp_max,
    BLOCK_SIZE: tl.constexpr,
    num_warps: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    output_idx = offset

    # Compute the corresponding input indices
    input_idx = output_idx

    # Load input
    input_val = tl.load(input_ptr + input_idx, mask=offset < input_shape)

    # Clamp value
    clamped_val = tl.where(input_val < clamp_min, clamp_min, input_val)
    clamped_val = tl.where(clamped_val > clamp_max, clamp_max, clamped_val)

    # Store output
    tl.store(output_ptr + output_idx, clamped_val)

# Triton kernel for max operation
@triton.jit
def triton_max_kernel(
    input_ptr, output_ptr,
    input_shape, output_shape,
    num_channels,
    BLOCK_SIZE: tl.constexpr,
    num_warps: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    output_idx = offset

    # Compute the corresponding input indices
    input_idx = output_idx
    input_idx = input_idx // num_channels + tl.arange(0, BLOCK_SIZE) * num_channels
    input_idx = input_idx + (output_idx % num_channels)

    # Load input
    input_val = tl.load(input_ptr + input_idx, mask=offset < input_shape)

    # Compute max
    max_val = tl.max(input_val)

    # Store output
    tl.store(output_ptr + output_idx, max_val)

# Custom CUDA C++ kernel for 3D convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <stdio.h>

__global__ void conv3d_kernel(
    const float* input, const float* weight, float* output,
    int input_shape, int weight_shape, int output_shape,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int dilation_d, int dilation_h, int dilation_w,
    int num_channels, int kernel_d, int kernel_h, int kernel_w,
    int group, int num_groups, int num_output_channels
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= output_shape) return;

    int out_idx = idx;
    int in_idx = out_idx;
    in_idx = in_idx // (num_output_channels * kernel_d * kernel_h * kernel_w);
    in_idx = in_idx * num_output_channels + threadIdx.x;
    in_idx = in_idx + (out_idx % (num_output_channels * kernel_d * kernel_h * kernel_w)) / num_output_channels;

    output[out_idx] = input[in_idx] * weight[in_idx];
}
"""

# Custom CUDA C++ kernel for instance normalization
cpp_sources += """
__global__ void instance_norm_kernel(
    const float* input, const float* mean, const float* var, float* output,
    int input_shape, int mean_shape, int var_shape, int output_shape,
    int num_channels, float eps
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= output_shape) return;

    int in_idx = idx;
    in_idx = in_idx // num_channels + threadIdx.x * num_channels;
    in_idx = in_idx + (idx % num_channels);

    float input_val = input[in_idx];
    float mean_val = mean[idx];
    float var_val = var[idx];

    float norm_val = (input_val - mean_val) / sqrtf(var_val + eps);
    output[idx] = norm_val;
}
"""

# Custom CUDA C++ kernel for clamp
cpp_sources += """
__global__ void clamp_kernel(
    const float* input, float* output,
    int input_shape, int output_shape,
    float clamp_min, float clamp_max
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= output_shape) return;

    float input_val = input[idx];
    float clamped_val = (input_val < clamp_min) ? clamp_min : (input_val > clamp_max) ? clamp_max : input_val;
    output[idx] = clamped_val;
}
"""

# Custom CUDA C++ kernel for max operation
cpp_sources += """
__global__ void max_kernel(
    const float* input, float* output,
    int input_shape, int output_shape,
    int num_channels
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= output_shape) return;

    int in_idx = idx;
    in_idx = in_idx // num_channels + threadIdx.x * num_channels;
    in_idx = in_idx + (idx % num_channels);

    float max_val = -INFINITY;
    for (int i = 0; i < num_channels; i++) {
        max_val = fmaxf(max_val, input[in_idx + i]);
    }
    output[idx] = max_val;
}
"""

# Load the CUDA C++ kernels
custom_ops = load_inline(
    name="custom_ops",
    cpp_sources=cpp_sources,
    functions=[
        "conv3d_kernel",
        "instance_norm_kernel",
        "clamp_kernel",
        "max_kernel"
    ],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, multiplier_shape, clamp_min, clamp_max):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.multiplier_shape = multiplier_shape
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

        # Initialize multiplier
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape))

    def forward(self, x):
        # 3D Convolution
        input_shape = x.shape
        output_shape = (input_shape[0], self.out_channels, input_shape[2], input_shape[3], input_shape[4])
        output = torch.empty(output_shape, dtype=x.dtype, device=x.device)

        # Launch 3D convolution kernel
        grid = (output_shape[0] * output_shape[1] * output_shape[2] * output_shape[3] * output_shape[4] + 255) // 256
        custom_ops.conv3d_kernel(
            x, self.multiplier, output,
            x.numel(), self.multiplier.numel(), output.numel(),
            1, 1, 1,
            0, 0, 0,
            1, 1, 1,
            self.in_channels, self.kernel_size, self.kernel_size, self.kernel_size,
            1, 1, self.out_channels,
            grid, 1
        )

        # Instance Normalization
        mean = torch.mean(output, dim=(2, 3, 4), keepdim=True)
        var = torch.var(output, dim=(2, 3, 4), keepdim=True)
        output = output - mean
        output = output / torch.sqrt(var + 1e-5)

        # Clamp
        output = torch.clamp(output, self.clamp_min, self.clamp_max)

        # Max operation
        output = torch.max(output, dim=1)[0]

        return output