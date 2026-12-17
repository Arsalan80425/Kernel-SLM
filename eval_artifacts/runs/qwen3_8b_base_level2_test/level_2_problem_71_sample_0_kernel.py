import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 2D convolution
@triton.jit
def conv2d_kernel(
    input_ptr, weight_ptr, output_ptr,
    input_channels, output_channels, kernel_size,
    stride, padding, batch_size, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off_b = pid * BLOCK_SIZE
    off_b = tl.arange(0, BLOCK_SIZE) + off_b
    off_b = tl.where(off_b >= batch_size, 0, off_b)

    # Compute the position in the input
    off_h = tl.arange(0, BLOCK_SIZE)
    off_w = tl.arange(0, BLOCK_SIZE)
    off_c = tl.arange(0, BLOCK_SIZE)

    # Compute the offset in the input
    input_offset = off_b[:, None, None, None] * input_channels * height * width
    input_offset += off_c[None, :, None, None] * height * width
    input_offset += off_h[None, None, :, None] * width
    input_offset += off_w[None, None, None, :]

    # Load input
    input_vals = tl.load(input_ptr + input_offset, mask=off_b < batch_size, other=0.0)

    # Compute the weight indices
    weight_offset = off_c[None, :, None, None] * kernel_size * kernel_size
    weight_offset += off_h[None, None, :, None] * kernel_size
    weight_offset += off_w[None, None, None, :]

    # Load weights
    weight_vals = tl.load(weight_ptr + weight_offset, other=0.0)

    # Compute the output
    output_vals = tl.sum(input_vals * weight_vals, axis=[1, 2, 3])

    # Store output
    output_offset = off_b[:, None, None, None] * output_channels * height * width
    output_offset += off_c[None, :, None, None] * height * width
    output_offset += off_h[None, None, :, None] * width
    output_offset += off_w[None, None, None, :]

    tl.store(output_ptr + output_offset, output_vals)

# Triton kernel for Leaky ReLU
@triton.jit
def leaky_relu_kernel(
    input_ptr, output_ptr,
    negative_slope,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    off_b = pid * BLOCK_SIZE
    off_b = tl.arange(0, BLOCK_SIZE) + off_b
    off_b = tl.where(off_b >= input_ptr.shape[0], 0, off_b)

    off_h = tl.arange(0, BLOCK_SIZE)
    off_w = tl.arange(0, BLOCK_SIZE)
    off_c = tl.arange(0, BLOCK_SIZE)

    input_offset = off_b[:, None, None, None] * input_ptr.shape[1] * input_ptr.shape[2] * input_ptr.shape[3]
    input_offset += off_c[None, :, None, None] * input_ptr.shape[2] * input_ptr.shape[3]
    input_offset += off_h[None, None, :, None] * input_ptr.shape[3]
    input_offset += off_w[None, None, None, :]

    input_vals = tl.load(input_ptr + input_offset, mask=off_b < input_ptr.shape[0], other=0.0)
    output_vals = tl.where(input_vals >= 0, input_vals, input_vals * negative_slope)
    tl.store(output_ptr + input_offset, output_vals)

# Custom CUDA C++ kernel for division
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void divide_kernel(float* input, float* output, float divisor, int N) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < N) {
        output[i] = input[i] / divisor;
    }
}
"""

# Custom CUDA C++ kernel for 2D convolution
cpp_sources += """
__global__ void conv2d_kernel(float* input, float* weight, float* output,
                              int input_channels, int output_channels, int kernel_size,
                              int stride, int padding, int batch_size, int height, int width) {
    int b = blockIdx.x;
    int c = threadIdx.x;
    int h = threadIdx.y;
    int w = threadIdx.z;

    int output_h = (b * height + h) / stride;
    int output_w = (b * width + w) / stride;

    float val = 0.0f;
    for (int kh = 0; kh < kernel_size; kh++) {
        for (int kw = 0; kw < kernel_size; kw++) {
            int input_h = h + kh - padding;
            int input_w = w + kw - padding;
            if (input_h >= 0 && input_h < height && input_w >= 0 && input_w < width) {
                int input_idx = b * input_channels * height * width + c * height * width + input_h * width + input_w;
                int weight_idx = c * kernel_size * kernel_size + kh * kernel_size + kw;
                val += input[input_idx] * weight[weight_idx];
            }
        }
    }
    output[b * output_channels * height * width + c * height * width + output_h * width + output_w] = val;
}
"""

# Custom CUDA C++ kernel for Leaky ReLU
cpp_sources += """
__global__ void leaky_relu_kernel(float* input, float* output, float negative_slope, int N) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < N) {
        output[i] = input[i] >= 0 ? input[i] : input[i] * negative_slope;
    }
}
"""

# Load the CUDA C++ kernels
load_inline(
    name="custom_kernels",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["divide_kernel", "conv2d_kernel", "leaky_relu_kernel"],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, divisor):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.divisor = divisor

    def forward(self, x):
        # Custom 2D convolution
        batch_size, in_channels, height, width = x.shape
        output_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = 1
        padding = 1

        # Allocate output
        output = torch.empty(batch_size, output_channels, height, width, device=x.device, dtype=x.dtype)

        # Launch convolution kernel
        grid = (batch_size,)
        conv2d_kernel[grid](x, torch.randn(output_channels, in_channels, kernel_size, kernel_size, device=x.device, dtype=x.dtype), output,
                            in_channels, output_channels, kernel_size, stride, padding, batch_size, height, width,
                            BLOCK_SIZE=128)

        # Custom division
        output = output / self.divisor

        # Custom Leaky ReLU
        output = output.to(torch.float32)
        output = output.contiguous()
        output = output.view(-1)
        N = output.numel()
        grid = (N + 255) // 256
        divide_kernel[grid, (256,)](output.data_ptr(), output.data_ptr(), self.divisor, N)
        output = output.view(batch_size, output_channels, height, width)

        # Launch Leaky ReLU kernel
        grid = (batch_size,)
        leaky_relu_kernel[grid](output, output, 0.01, N)

        return output