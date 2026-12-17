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
    tl.store(output_ptr + off_out, output)

# Triton kernel for max pooling
@triton.jit
def max_pool_kernel(
    input_ptr, output_ptr,
    kernel_size, stride,
    BLOCK_SIZE: tl.constexpr
):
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
    tl.store(output_ptr + off_out, output)

# Triton kernel for hardtanh activation
@triton.jit
def hardtanh_kernel(
    input_ptr, output_ptr,
    min_val, max_val,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    off = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    input = tl.load(input_ptr + off, mask=off < input.shape[0], other=0.0)
    output = tl.where(input < min_val, min_val, input)
    output = tl.where(input > max_val, max_val, output)
    tl.store(output_ptr + off, output)

# Triton kernel for mean operation
@triton.jit
def mean_kernel(
    input_ptr, output_ptr,
    height, width,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    off = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    input = tl.load(input_ptr + off, mask=off < input.shape[0], other=0.0)
    # Compute mean over height and width
    mean = tl.sum(input, axis=1) / (height * width)
    tl.store(output_ptr + off, mean)

# Triton kernel for tanh activation
@triton.jit
def tanh_kernel(
    input_ptr, output_ptr,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    off = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    input = tl.load(input_ptr + off, mask=off < input.shape[0], other=0.0)
    output = tl.tanh(input)
    tl.store(output_ptr + off, output)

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
    int batch = blockIdx.x;
    int out_h = blockIdx.y;
    int out_w = blockIdx.z;
    int out_c = threadIdx.x;
    int in_c = threadIdx.y;

    int in_h = (out_h * stride) - padding;
    int in_w = (out_w * stride) - padding;

    float val = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int in_h_idx = in_h + kh;
            int in_w_idx = in_w + kw;
            if (in_h_idx >= 0 && in_h_idx < height && in_w_idx >= 0 && in_w_idx < width) {
                val += input[batch * in_channels * height * width + in_c * height * width + in_h_idx * width + in_w_idx];
            }
        }
    }
    output[batch * out_channels * height * width + out_c * height * width + out_h * width + out_w] = val;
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
    int height,
    int width
) {
    int batch = blockIdx.x;
    int out_h = blockIdx.y;
    int out_w = blockIdx.z;
    int out_c = threadIdx.x;

    float max_val = -INFINITY;
    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int in_h = out_h * stride + kh;
            int in_w = out_w * stride + kw;
            if (in_h >= 0 && in_h < height && in_w >= 0 && in_w < width) {
                float val = input[batch * height * width + in_h * width + in_w];
                if (val > max_val) {
                    max_val = val;
                }
            }
        }
    }
    output[batch * height * width + out_h * width + out_w] = max_val;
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
    int height,
    int width
) {
    int batch = blockIdx.x;
    int h = blockIdx.y;
    int w = blockIdx.z;
    int c = threadIdx.x;

    float val = input[batch * height * width + h * width + w];
    val = fmaxf(fminf(val, max_val), min_val);
    output[batch * height * width + h * width + w] = val;
}
"""

# Custom CUDA C++ kernel for mean operation
cpp_sources += """
__global__ void mean_kernel(
    const float* input,
    float* output,
    int batch_size,
    int height,
    int width
) {
    int batch = blockIdx.x;
    int h = blockIdx.y;
    int w = blockIdx.z;
    int c = threadIdx.x;

    float sum = 0.0f;
    for (int i = 0; i < height; ++i) {
        for (int j = 0; j < width; ++j) {
            sum += input[batch * height * width + i * width + j];
        }
    }
    output[batch * height * width + h * width + w] = sum / (height * width);
}
"""

# Custom CUDA C++ kernel for tanh activation
cpp_sources += """
__global__ void tanh_kernel(
    const float* input,
    float* output,
    int batch_size,
    int height,
    int width
) {
    int batch = blockIdx.x;
    int h = blockIdx.y;
    int w = blockIdx.z;
    int c = threadIdx.x;

    float val = input[batch * height * width + h * width + w];
    output[batch * height * width + h * width + w] = tanhf(val);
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
        batch_size, in_channels, height, width = x.shape

        # Transposed Convolution
        out_channels = self.out_channels
        out_height = (height - 1) * self.stride + self.padding
        out_width = (width - 1) * self.stride + self.padding
        output = torch.empty(batch_size, out_channels, out_height, out_width, device=x.device, dtype=x.dtype)
        grid = (batch_size, out_height, out_width)
        custom_ops.conv_transpose_kernel[grid](x, output, self.in_channels, self.out_channels, self.kernel_size, self.stride, self.padding, batch_size, height, width)

        # Max Pooling
        out_height = (out_height + self.maxpool_kernel_size - 1) // self.maxpool_stride
        out_width = (out_width + self.maxpool_kernel_size - 1) // self.maxpool_stride
        output = output.view(batch_size, out_channels, out_height, out_width)
        output = output.contiguous()
        output = torch.empty(batch_size, out_channels, out_height, out_width, device=x.device, dtype=x.dtype)
        grid = (batch_size, out_height, out_width)
        custom_ops.max_pool_kernel[grid](output, output, self.maxpool_kernel_size, self.maxpool_stride, batch_size, out_height, out_width)

        # Hardtanh
        output = output.contiguous()
        output = torch.empty(batch_size, out_channels, out_height, out_width, device=x.device, dtype=x.dtype)
        grid = (batch_size, out_height, out_width)
        custom_ops.hardtanh_kernel[grid](output, output, self.hardtanh_min, self.hardtanh_max, batch_size, out_height, out_width)

        # Mean
        output = output.view(batch_size, out_channels, out_height, out_width)
        output = output.contiguous()
        output = torch.empty(batch_size, out_channels, out_height, out_width, device=x.device, dtype=x.dtype)
        grid = (batch_size, out_height, out_width)
        custom_ops.mean_kernel[grid](output, output, batch_size, out_height, out_width)

        # Tanh
        output = output.contiguous()
        output = torch.empty(batch_size, out_channels, out_height, out_width, device=x.device, dtype=x.dtype)
        grid = (batch_size, out_height, out_width)
        custom_ops.tanh_kernel[grid](output, output, batch_size, out_height, out_width)

        return output