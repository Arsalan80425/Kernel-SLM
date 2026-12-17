import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for transposed convolution
@triton.jit
def transposed_conv_kernel(
    input_ptr, output_ptr, weight_ptr, bias_ptr,
    input_channels, output_channels, kernel_size, stride, padding, output_padding,
    batch_size, height, width, out_height, out_width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off_out = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    off_out = tl.reshape(off_out, (BLOCK_SIZE,))

    # Compute the corresponding input positions
    input_offsets = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    for i in range(kernel_size):
        input_offsets += tl.arange(0, BLOCK_SIZE) * (stride * (i + 1) - i)
    input_offsets = tl.reshape(input_offsets, (BLOCK_SIZE,))

    # Load input
    input_vals = tl.load(input_ptr + input_offsets, mask=off_out < (batch_size * input_channels * height * width), other=0.0)

    # Compute output
    output_vals = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for i in range(kernel_size):
        input_offsets = tl.arange(0, BLOCK_SIZE) * (stride * (i + 1) - i)
        input_vals = tl.load(input_ptr + input_offsets, mask=off_out < (batch_size * input_channels * height * width), other=0.0)
        output_vals += tl.dot(input_vals, weight_ptr + i * input_channels)

    # Add bias
    output_vals += tl.load(bias_ptr + tl.arange(0, BLOCK_SIZE), mask=off_out < (batch_size * output_channels), other=0.0)

    # Apply tanh
    output_vals = tl.tanh(output_vals)

    # Store output
    tl.store(output_ptr + off_out, output_vals)

# Triton kernel launcher
def transposed_conv_launcher(
    input, output, weight, bias,
    input_channels, output_channels, kernel_size, stride, padding, output_padding,
    batch_size, height, width, out_height, out_width
):
    num_elements = batch_size * output_channels * out_height * out_width
    grid = (triton.cdiv(num_elements, 128),)
    transposed_conv_kernel[grid](
        input, output, weight, bias,
        input_channels, output_channels, kernel_size, stride, padding, output_padding,
        batch_size, height, width, out_height, out_width,
        BLOCK_SIZE=128
    )

# Custom CUDA C++ kernel for transposed convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <math_functions.h>

__global__ void transposed_conv_kernel(
    const float* input, float* output, const float* weight, const float* bias,
    int input_channels, int output_channels, int kernel_size, int stride, int padding, int output_padding,
    int batch_size, int height, int width, int out_height, int out_width
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= batch_size * output_channels * out_height * out_width) return;

    int out_c = idx / (out_height * out_width);
    int out_h = (idx / out_width) % out_height;
    int out_w = idx % out_width;

    float val = 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
        int in_h = out_h - k;
        int in_w = out_w - k;
        if (in_h >= 0 && in_h < height && in_w >= 0 && in_w < width) {
            int in_c = 0;
            for (int i = 0; i < input_channels; ++i) {
                int in_idx = (in_c + i) * height * width + in_h * width + in_w;
                int out_idx = (out_c * input_channels + i) * out_height * out_width + out_h * out_width + out_w;
                val += input[in_idx] * weight[i * output_channels + out_c];
            }
        }
    }
    val += bias[out_c];
    val = tanh(val);
    output[idx] = val;
}
"""

# Load inline CUDA C++ kernel
cuda_kernel = load_inline(
    name="transposed_conv_kernel",
    cpp_sources=cpp_sources,
    functions=["transposed_conv_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape, stride=2, padding=1, output_padding=1):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.bias = nn.Parameter(torch.randn(bias_shape, dtype=torch.bfloat16))

    def forward(self, x):
        batch_size, in_channels, height, width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding
        output_padding = self.output_padding

        # Compute output dimensions
        out_height = (height - 1) * stride + kernel_size - 2 * padding + output_padding
        out_width = (width - 1) * stride + kernel_size - 2 * padding + output_padding

        # Allocate output
        output = torch.empty((batch_size, out_channels, out_height, out_width), dtype=x.dtype)

        # Convert to FP32 for computation
        x = x.to(torch.float32)
        output = output.to(torch.float32)

        # Launch Triton kernel
        transposed_conv_launcher(
            x, output, self.weight, self.bias,
            in_channels, out_channels, kernel_size, stride, padding, output_padding,
            batch_size, height, width, out_height, out_width
        )

        # Convert back to original dtype
        output = output.to(x.dtype)

        return output