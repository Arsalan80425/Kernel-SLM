import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for transposed convolution
@triton.jit
def conv_transpose_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, kernel_size, stride, padding,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off_out = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    off_out = tl.reshape(off_out, (BLOCK_SIZE, 1, 1, 1))
    output = tl.load(output_ptr + off_out, mask=off_out < output.shape[0], other=0.0)

    # Compute the corresponding input positions
    # For each output position, we need to find the input positions
    # that contribute to it via transposed convolution
    # This is a simplified version assuming stride=1 and padding=0
    # In practice, this would need to be generalized
    input_positions = off_out // (kernel_size * kernel_size)
    input_positions = tl.reshape(input_positions, (BLOCK_SIZE, 1, 1, 1))
    input = tl.load(input_ptr + input_positions, mask=input_positions < input.shape[0], other=0.0)

    # Apply transposed convolution (simplified)
    # This is a placeholder and needs to be replaced with actual kernel weights
    # For the purpose of this example, we assume identity weights
    output = input

    # Store the result
    tl.store(output_ptr + off_out, output)

# Triton kernel for max pooling
@triton.jit
def max_pool_kernel(
    input_ptr, output_ptr,
    kernel_size, stride,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off_out = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    off_out = tl.reshape(off_out, (BLOCK_SIZE, 1, 1, 1))
    output = tl.load(output_ptr + off_out, mask=off_out < output.shape[0], other=-float('inf'))

    # Compute the corresponding input positions
    input_positions = off_out * stride
    input_positions = tl.reshape(input_positions, (BLOCK_SIZE, 1, 1, 1))
    input = tl.load(input_ptr + input_positions, mask=input_positions < input.shape[0], other=-float('inf'))

    # Apply max pooling
    output = tl.max(input, axis=2)
    output = tl.max(output, axis=3)

    # Store the result
    tl.store(output_ptr + off_out, output)

# Triton kernel for hardtanh activation
@triton.jit
def hardtanh_kernel(
    input_ptr, output_ptr,
    min_val, max_val,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off_out = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    off_out = tl.reshape(off_out, (BLOCK_SIZE, 1, 1, 1))
    input = tl.load(input_ptr + off_out, mask=off_out < input.shape[0], other=0.0)

    # Apply hardtanh
    output = tl.where(input < min_val, min_val, input)
    output = tl.where(input > max_val, max_val, output)

    # Store the result
    tl.store(output_ptr + off_out, output)

# Triton kernel for mean operation
@triton.jit
def mean_kernel(
    input_ptr, output_ptr,
    height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off_out = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    off_out = tl.reshape(off_out, (BLOCK_SIZE, 1, 1, 1))
    input = tl.load(input_ptr + off_out, mask=off_out < input.shape[0], other=0.0)

    # Compute the mean over height and width
    # This is a simplified version assuming height and width are divisible by BLOCK_SIZE
    # In practice, this would need to be generalized
    input = tl.sum(input, axis=2)
    input = tl.sum(input, axis=3)
    input = input / (height * width)

    # Store the result
    tl.store(output_ptr + off_out, input)

# Triton kernel for tanh activation
@triton.jit
def tanh_kernel(
    input_ptr, output_ptr,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off_out = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    off_out = tl.reshape(off_out, (BLOCK_SIZE, 1, 1, 1))
    input = tl.load(input_ptr + off_out, mask=off_out < input.shape[0], other=0.0)

    # Apply tanh
    output = tl.tanh(input)

    # Store the result
    tl.store(output_ptr + off_out, output)

# Custom CUDA C++ kernel for transposed convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <math_constants.h>

__global__ void conv_transpose_kernel(
    const float* input,
    float* output,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int batch_size,
    int height,
    int width
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= batch_size * out_channels * height * width) return;

    int b = idx / (out_channels * height * width);
    int c = (idx / (height * width)) % out_channels;
    int h = (idx / width) % height;
    int w = idx % width;

    float val = 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
        for (int l = 0; l < kernel_size; ++l) {
            int in_h = h - k + padding;
            int in_w = w - l + padding;
            if (in_h >= 0 && in_h < height && in_w >= 0 && in_w < width) {
                int in_idx = b * in_channels * height * width + (c / kernel_size) * height * width + in_h * width + in_w;
                val += input[in_idx];
            }
        }
    }

    output[idx] = val;
}
"""

# Custom CUDA C++ kernel for max pooling
cpp_sources += """
__global__ void max_pool_kernel(
    const float* input,
    float* output,
    int kernel_size,
    int stride,
    int batch_size,
    int in_channels,
    int height,
    int width
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= batch_size * in_channels * height * width) return;

    int b = idx / (in_channels * height * width);
    int c = (idx / (height * width)) % in_channels;
    int h = (idx / width) % height;
    int w = idx % width;

    float max_val = -INFINITY;
    for (int k = 0; k < kernel_size; ++k) {
        for (int l = 0; l < kernel_size; ++l) {
            int in_h = h - k;
            int in_w = w - l;
            if (in_h >= 0 && in_h < height && in_w >= 0 && in_w < width) {
                int in_idx = b * in_channels * height * width + c * height * width + in_h * width + in_w;
                if (input[in_idx] > max_val) {
                    max_val = input[in_idx];
                }
            }
        }
    }

    output[idx] = max_val;
}
"""

# Custom CUDA C++ kernel for hardtanh activation
cpp_sources += """
__global__ void hardtanh_kernel(
    const float* input,
    float* output,
    float min_val,
    float max_val,
    int batch_size,
    int in_channels,
    int height,
    int width
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= batch_size * in_channels * height * width) return;

    int b = idx / (in_channels * height * width);
    int c = (idx / (height * width)) % in_channels;
    int h = (idx / width) % height;
    int w = idx % width;

    float val = input[idx];
    if (val < min_val) val = min_val;
    if (val > max_val) val = max_val;

    output[idx] = val;
}
"""

# Custom CUDA C++ kernel for mean operation
cpp_sources += """
__global__ void mean_kernel(
    const float* input,
    float* output,
    int batch_size,
    int in_channels,
    int height,
    int width
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= batch_size * in_channels) return;

    int b = idx / in_channels;
    int c = idx % in_channels;

    float sum = 0.0f;
    for (int h = 0; h < height; ++h) {
        for (int w = 0; w < width; ++w) {
            int in_idx = b * in_channels * height * width + c * height * width + h * width + w;
            sum += input[in_idx];
        }
    }

    output[idx] = sum / (height * width);
}
"""

# Custom CUDA C++ kernel for tanh activation
cpp_sources += """
__global__ void tanh_kernel(
    const float* input,
    float* output,
    int batch_size,
    int in_channels,
    int height,
    int width
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= batch_size * in_channels) return;

    int b = idx / in_channels;
    int c = idx % in_channels;

    float val = input[idx];
    output[idx] = tanh(val);
}
"""

# Load the CUDA C++ kernels
custom_ops = load_inline(
    name="custom_ops",
    cpp_sources=cpp_sources,
    functions=[
        "conv_transpose_kernel",
        "max_pool_kernel",
        "hardtanh_kernel",
        "mean_kernel",
        "tanh_kernel"
    ],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, maxpool_kernel_size, maxpool_stride, hardtanh_min, hardtanh_max):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.maxpool_kernel_size = maxpool_kernel_size
        self.maxpool_stride = maxpool_stride
        self.hardtanh_min = hardtanh_min
        self.hardtanh_max = hardtanh_max

    def forward(self, x):
        # Transposed convolution
        batch_size, in_channels, height, width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding

        # Output shape after transposed convolution
        out_height = (height - 1) * stride + kernel_size - 2 * padding
        out_width = (width - 1) * stride + kernel_size - 2 * padding

        output = torch.empty(batch_size, out_channels, out_height, out_width, device=x.device, dtype=x.dtype)
        custom_ops.conv_transpose_kernel(
            input=x,
            output=output,
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            batch_size=batch_size,
            height=height,
            width=width,
            grid=(out_channels * out_height * out_width, 1, 1),
            block=(128, 1, 1)
        )

        # Max pooling
        kernel_size = self.maxpool_kernel_size
        stride = self.maxpool_stride
        out_height = (out_height - 1) // stride + 1
        out_width = (out_width - 1) // stride + 1
        output = output.view(batch_size, out_channels, out_height, out_width)
        output = output.contiguous()
        output = torch.empty(batch_size, out_channels, out_height, out_width, device=x.device, dtype=x.dtype)
        custom_ops.max_pool_kernel(
            input=output,
            output=output,
            kernel_size=kernel_size,
            stride=stride,
            batch_size=batch_size,
            in_channels=out_channels,
            height=out_height,
            width=out_width,
            grid=(out_channels * out_height * out_width, 1, 1),
            block=(128, 1, 1)
        )

        # Hardtanh activation
        output = output.view(batch_size, out_channels, out_height, out_width)
        output = torch.empty(batch_size, out_channels, out_height, out_width, device=x.device, dtype=x.dtype)
        custom_ops.hardtanh_kernel(
            input=output,
            output=output,
            min_val=self.hardtanh_min,
            max_val=self.hardtanh_max,
            batch_size=batch_size,
            in_channels=out_channels,
            height=out_height,
            width=out_width,
            grid=(out_channels * out_height * out_width, 1, 1),
            block=(128, 1, 1)
        )

        # Mean operation
        output = output.view(batch_size, out_channels, out_height, out_width)
        output = torch.empty(batch_size, out_channels, 1, 1, device=x.device, dtype=x.dtype)
        custom_ops.mean_kernel(
            input=output,
            output=output,
            batch_size=batch_size,
            in_channels=out_channels,
            height=out_height,
            width=out_width,
            grid=(out_channels, 1, 1),
            block=(128, 1, 1)
        )

        # Tanh activation
        output = output.view(batch_size, out_channels, 1, 1)
        output = torch.empty(batch_size, out_channels, 1, 1, device=x.device, dtype=x.dtype)
        custom_ops.tanh_kernel(
            input=output,
            output=output,
            batch_size=batch_size,
            in_channels=out_channels,
            height=1,
            width=1,
            grid=(out_channels, 1, 1),
            block=(128, 1, 1)
        )

        return output