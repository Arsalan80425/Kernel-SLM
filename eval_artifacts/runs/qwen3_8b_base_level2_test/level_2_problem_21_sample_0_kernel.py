import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for convolution
@triton.jit
def conv_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, kernel_size,
    stride, padding, dilation,
    batch_size, height, width,
    num_blocks, block_size,
    group_size, group_idx,
    num_warps=4, num_stages=4
):
    # Each thread handles one output element
    pid = tl.program_id(0)
    block_idx = pid // (block_size * block_size)
    block_id = pid % (block_size * block_size)
    block_row = block_id // block_size
    block_col = block_id % block_size

    # Compute the output position
    out_h = block_row + padding
    out_w = block_col + padding
    out_idx = (out_h * width + out_w) + (block_idx * block_size * block_size)

    # Compute the input positions
    in_h_start = out_h - (kernel_size // 2)
    in_w_start = out_w - (kernel_size // 2)
    in_h_end = in_h_start + kernel_size
    in_w_end = in_w_start + kernel_size

    # Initialize the output value
    out_val = 0.0

    # Iterate over the input positions
    for i in range(kernel_size):
        for j in range(kernel_size):
            in_h = in_h_start + i
            in_w = in_w_start + j
            in_idx = (in_h * width + in_w) + (block_idx * block_size * block_size)
            in_val = tl.load(input_ptr + in_idx, boundary_check=(0, 1))
            out_val += in_val

    # Store the output value
    tl.store(output_ptr + out_idx, out_val)

# Triton kernel for group normalization
@triton.jit
def group_norm_kernel(
    input_ptr, output_ptr,
    num_groups, group_size, eps,
    batch_size, height, width,
    num_blocks, block_size,
    num_warps=4, num_stages=4
):
    # Each thread handles one output element
    pid = tl.program_id(0)
    block_idx = pid // (block_size * block_size)
    block_id = pid % (block_size * block_size)
    block_row = block_id // block_size
    block_col = block_id % block_size

    # Compute the output position
    out_h = block_row
    out_w = block_col
    out_idx = (out_h * width + out_w) + (block_idx * block_size * block_size)

    # Compute the group index
    group_idx = (block_idx // (height * width)) % num_groups

    # Compute the input position
    in_idx = out_idx

    # Load the input value
    in_val = tl.load(input_ptr + in_idx, boundary_check=(0, 1))

    # Compute mean and variance
    mean = 0.0
    var = 0.0
    for i in range(block_size):
        for j in range(block_size):
            in_idx = (block_row + i) * width + (block_col + j)
            in_val = tl.load(input_ptr + in_idx, boundary_check=(0, 1))
            mean += in_val
            var += in_val * in_val

    mean /= block_size * block_size
    var /= block_size * block_size
    var -= mean * mean

    # Normalize
    out_val = (in_val - mean) / tl.sqrt(var + eps)

    # Store the output value
    tl.store(output_ptr + out_idx, out_val)

# Triton kernel for sigmoid
@triton.jit
def sigmoid_kernel(
    input_ptr, output_ptr,
    batch_size, height, width,
    num_blocks, block_size,
    num_warps=4, num_stages=4
):
    # Each thread handles one output element
    pid = tl.program_id(0)
    block_idx = pid // (block_size * block_size)
    block_id = pid % (block_size * block_size)
    block_row = block_id // block_size
    block_col = block_id % block_size

    # Compute the output position
    out_h = block_row
    out_w = block_col
    out_idx = (out_h * width + out_w) + (block_idx * block_size * block_size)

    # Load the input value
    in_val = tl.load(input_ptr + out_idx, boundary_check=(0, 1))

    # Compute sigmoid
    out_val = 1.0 / (1.0 + tl.exp(-in_val))

    # Store the output value
    tl.store(output_ptr + out_idx, out_val)

# Triton kernel for bias and scale
@triton.jit
def bias_scale_kernel(
    input_ptr, bias_ptr, scale_ptr, output_ptr,
    in_channels, out_channels, kernel_size,
    stride, padding, dilation,
    batch_size, height, width,
    num_blocks, block_size,
    num_warps=4, num_stages=4
):
    # Each thread handles one output element
    pid = tl.program_id(0)
    block_idx = pid // (block_size * block_size)
    block_id = pid % (block_size * block_size)
    block_row = block_id // block_size
    block_col = block_id % block_size

    # Compute the output position
    out_h = block_row + padding
    out_w = block_col + padding
    out_idx = (out_h * width + out_w) + (block_idx * block_size * block_size)

    # Load the input value
    in_val = tl.load(input_ptr + out_idx, boundary_check=(0, 1))

    # Load the bias and scale values
    bias_val = tl.load(bias_ptr + out_idx, boundary_check=(0, 1))
    scale_val = tl.load(scale_ptr + out_idx, boundary_check=(0, 1))

    # Apply bias and scale
    out_val = in_val + bias_val
    out_val *= scale_val

    # Store the output value
    tl.store(output_ptr + out_idx, out_val)

# Custom CUDA C++ kernel for convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <stdio.h>

__global__ void conv_kernel(
    const float* input,
    float* output,
    int in_channels, int out_channels, int kernel_size,
    int stride, int padding, int dilation,
    int batch_size, int height, int width,
    int num_blocks, int block_size,
    int group_size, int group_idx
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int block_idx = pid / (block_size * block_size);
    int block_id = pid % (block_size * block_size);
    int block_row = block_id / block_size;
    int block_col = block_id % block_size;

    int out_h = block_row + padding;
    int out_w = block_col + padding;
    int out_idx = (out_h * width + out_w) + (block_idx * block_size * block_size);

    int in_h_start = out_h - (kernel_size / 2);
    int in_w_start = out_w - (kernel_size / 2);
    int in_h_end = in_h_start + kernel_size;
    int in_w_end = in_w_start + kernel_size;

    float out_val = 0.0f;

    for (int i = 0; i < kernel_size; i++) {
        for (int j = 0; j < kernel_size; j++) {
            int in_h = in_h_start + i;
            int in_w = in_w_start + j;
            int in_idx = (in_h * width + in_w) + (block_idx * block_size * block_size);
            out_val += input[in_idx];
        }
    }

    output[out_idx] = out_val;
}
"""

# Custom CUDA C++ kernel for group normalization
cpp_sources += """
__global__ void group_norm_kernel(
    const float* input,
    float* output,
    int num_groups, int group_size, float eps,
    int batch_size, int height, int width,
    int num_blocks, int block_size
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int block_idx = pid / (block_size * block_size);
    int block_id = pid % (block_size * block_size);
    int block_row = block_id / block_size;
    int block_col = block_id % block_size;

    int out_h = block_row;
    int out_w = block_col;
    int out_idx = (out_h * width + out_w) + (block_idx * block_size * block_size);

    int group_idx = (block_idx / (height * width)) % num_groups;

    float in_val = input[out_idx];

    float mean = 0.0f;
    float var = 0.0f;

    for (int i = 0; i < block_size; i++) {
        for (int j = 0; j < block_size; j++) {
            int in_idx = (block_row + i) * width + (block_col + j);
            float val = input[in_idx];
            mean += val;
            var += val * val;
        }
    }

    mean /= (block_size * block_size);
    var /= (block_size * block_size);
    var -= mean * mean;

    output[out_idx] = (in_val - mean) / sqrtf(var + eps);
}
"""

# Custom CUDA C++ kernel for sigmoid
cpp_sources += """
__global__ void sigmoid_kernel(
    const float* input,
    float* output,
    int batch_size, int height, int width,
    int num_blocks, int block_size
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int block_idx = pid / (block_size * block_size);
    int block_id = pid % (block_size * block_size);
    int block_row = block_id / block_size;
    int block_col = block_id % block_size;

    int out_h = block_row;
    int out_w = block_col;
    int out_idx = (out_h * width + out_w) + (block_idx * block_size * block_size);

    float in_val = input[out_idx];
    float out_val = 1.0f / (1.0f + expf(-in_val));

    output[out_idx] = out_val;
}
"""

# Custom CUDA C++ kernel for bias and scale
cpp_sources += """
__global__ void bias_scale_kernel(
    const float* input,
    const float* bias,
    const float* scale,
    float* output,
    int in_channels, int out_channels, int kernel_size,
    int stride, int padding, int dilation,
    int batch_size, int height, int width,
    int num_blocks, int block_size
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int block_idx = pid / (block_size * block_size);
    int block_id = pid % (block_size * block_size);
    int block_row = block_id / block_size;
    int block_col = block_id % block_size;

    int out_h = block_row + padding;
    int out_w = block_col + padding;
    int out_idx = (out_h * width + out_w) + (block_idx * block_size * block_size);

    float in_val = input[out_idx];
    float bias_val = bias[out_idx];
    float scale_val = scale[out_idx];

    output[out_idx] = (in_val + bias_val) * scale_val;
}
"""

# Load the CUDA C++ kernels
cpp_extension = load_inline(
    name="model_new",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=[
        "conv_kernel",
        "group_norm_kernel",
        "sigmoid_kernel",
        "bias_scale_kernel"
    ],
    verbose=True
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
        # Get input dimensions
        batch_size, in_channels, height, width = x.shape

        # Compute output dimensions
        out_height = (height + 2 * self.padding - self.kernel_size) // self.stride + 1
        out_width = (width + 2 * self.padding - self.kernel_size) // self.stride + 1

        # Allocate output tensor
        output = torch.empty(batch_size, self.out_channels, out_height, out_width, device=x.device, dtype=x.dtype)

        # Launch convolution kernel
        num_blocks = (out_height * out_width + block_size * block_size - 1) // (block_size * block_size)
        grid = (num_blocks, 1, 1)
        block = (block_size, 1, 1)
        cpp_extension.conv_kernel(
            input=x,
            output=output,
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            batch_size=batch_size,
            height=height,
            width=width,
            num_blocks=num_blocks,
            block_size=block_size,
            group_size=self.group_size,
            group_idx=self.group_idx,
            grid=grid,
            block=block
        )

        # Apply bias and scale
        cpp_extension.bias_scale_kernel(
            input=output,
            bias=self.bias,
            scale=self.scale,
            output=output,
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            batch_size=batch_size,
            height=height,
            width=width,
            num_blocks=num_blocks,
            block_size=block_size
        )

        # Apply sigmoid
        cpp_extension.sigmoid_kernel(
            input=output,
            output=output,
            batch_size=batch_size,
            height=out_height,
            width=out_width,
            num_blocks=num_blocks,
            block_size=block_size
        )

        # Apply group normalization
        cpp_extension.group_norm_kernel(
            input=output,
            output=output,
            num_groups=self.num_groups,
            group_size=self.group_size,
            eps=1e-5,
            batch_size=batch_size,
            height=out_height,
            width=out_width,
            num_blocks=num_blocks,
            block_size=block_size
        )

        return output