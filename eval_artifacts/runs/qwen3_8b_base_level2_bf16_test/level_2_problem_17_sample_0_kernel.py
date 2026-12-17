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
    pid = tl.program_id(axis=0)
    off_b = pid * BLOCK_SIZE
    off_b = tl.arange(0, BLOCK_SIZE) + off_b
    off_b = tl.reshape(off_b, (BLOCK_SIZE,))

    # Compute the position in the input
    off_h = tl.arange(0, BLOCK_SIZE)
    off_w = tl.arange(0, BLOCK_SIZE)
    off_c = tl.arange(0, output_channels)

    # Compute the offset in the input
    input_offset = off_b[:, None, None, None] * input_channels * height * width
    input_offset += off_c[None, :, None, None] * height * width
    input_offset += off_h[None, None, :, None] * width
    input_offset += off_w[None, None, None, :]

    # Load input
    input_vals = tl.load(input_ptr + input_offset, mask=off_b < batch_size, other=0.0)

    # Compute the weight offset
    weight_offset = off_c[:, None, None, None] * kernel_size * kernel_size
    weight_offset += off_h[None, :, None, None] * kernel_size
    weight_offset += off_w[None, None, :, None]

    # Load weights
    weight_vals = tl.load(weight_ptr + weight_offset, other=0.0)

    # Compute the output
    output_vals = tl.sum(input_vals * weight_vals, axis=(1, 2, 3))
    output_vals = output_vals / tl.sum(weight_vals, axis=(1, 2, 3))

    # Store output
    output_offset = off_b[:, None, None, None] * output_channels * height * width
    output_offset += off_c[None, :, None, None] * height * width
    output_offset += off_h[None, None, :, None] * width
    output_offset += off_w[None, None, None, :]

    tl.store(output_ptr + output_offset, output_vals)

# Triton kernel for instance normalization
@triton.jit
def instance_norm_kernel(
    input_ptr, output_ptr,
    input_channels, height, width,
    eps, batch_size,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(axis=0)
    off_b = pid * BLOCK_SIZE
    off_b = tl.arange(0, BLOCK_SIZE) + off_b
    off_b = tl.reshape(off_b, (BLOCK_SIZE,))

    # Compute the position in the input
    off_c = tl.arange(0, input_channels)
    off_h = tl.arange(0, BLOCK_SIZE)
    off_w = tl.arange(0, BLOCK_SIZE)

    # Compute the offset in the input
    input_offset = off_b[:, None, None, None] * input_channels * height * width
    input_offset += off_c[None, :, None, None] * height * width
    input_offset += off_h[None, None, :, None] * width
    input_offset += off_w[None, None, None, :]

    # Load input
    input_vals = tl.load(input_ptr + input_offset, mask=off_b < batch_size, other=0.0)

    # Compute mean and variance
    mean = tl.sum(input_vals, axis=(1, 2, 3)) / (input_channels * height * width)
    var = tl.sum((input_vals - mean) ** 2, axis=(1, 2, 3)) / (input_channels * height * width)

    # Normalize
    output_vals = (input_vals - mean) / tl.sqrt(var + eps)

    # Store output
    output_offset = off_b[:, None, None, None] * input_channels * height * width
    output_offset += off_c[None, :, None, None] * height * width
    output_offset += off_h[None, None, :, None] * width
    output_offset += off_w[None, None, None, :]

    tl.store(output_ptr + output_offset, output_vals)

# Custom CUDA C++ kernel for convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void conv2d_kernel(
    const half* input, const half* weight, half* output,
    int input_channels, int output_channels, int kernel_size,
    int stride, int padding, int batch_size, int height, int width
) {
    int b = blockIdx.x;
    int c = threadIdx.x;
    int h = threadIdx.y;
    int w = threadIdx.z;

    int input_offset = b * input_channels * height * width;
    input_offset += c * height * width;
    input_offset += h * width;
    input_offset += w;

    int weight_offset = c * kernel_size * kernel_size;
    weight_offset += h * kernel_size;
    weight_offset += w;

    float sum = 0.0f;
    for (int i = 0; i < kernel_size; ++i) {
        for (int j = 0; j < kernel_size; ++j) {
            int input_idx = input_offset + i * width + j;
            int weight_idx = weight_offset + i * kernel_size + j;
            sum += __half2float(input[input_idx]) * __half2float(weight[weight_idx]);
        }
    }

    output[b * output_channels * height * width + c * height * width + h * width + w] = __float2half(sum);
}
"""

# Custom CUDA C++ kernel for instance normalization
cpp_sources += """
__global__ void instance_norm_kernel(
    const half* input, half* output,
    int input_channels, int height, int width,
    float eps, int batch_size
) {
    int b = blockIdx.x;
    int c = threadIdx.x;
    int h = threadIdx.y;
    int w = threadIdx.z;

    int input_offset = b * input_channels * height * width;
    input_offset += c * height * width;
    input_offset += h * width;
    input_offset += w;

    float mean = 0.0f;
    float var = 0.0f;
    for (int i = 0; i < height; ++i) {
        for (int j = 0; j < width; ++j) {
            int idx = input_offset + i * width + j;
            float val = __half2float(input[idx]);
            mean += val;
            var += val * val;
        }
    }
    mean /= (height * width);
    var = (var / (height * width)) - mean * mean;

    float inv_std = 1.0f / sqrtf(var + eps);
    output[b * input_channels * height * width + c * height * width + h * width + w] = (float)(__half2float(input[input_offset + h * width + w]) - mean) * inv_std;
}
"""

# Load the CUDA C++ kernels
conv_kernel = load_inline(
    name="conv2d_kernel",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["conv2d_kernel"],
    verbose=False
)

instance_norm_kernel = load_inline(
    name="instance_norm_kernel",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["instance_norm_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, divide_by):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.divide_by = divide_by

    def forward(self, x):
        # Convolution
        input = x
        output = torch.empty_like(x, dtype=torch.bfloat16)
        conv_kernel(
            input, self.weight, output,
            self.in_channels, self.out_channels, self.kernel_size,
            1, 1, x.size(0), x.size(2), x.size(3),
            grid=(x.size(0), 1, 1)
        )
        # Instance Normalization
        instance_norm_kernel(
            output, output,
            self.out_channels, x.size(2), x.size(3),
            1e-5, x.size(0),
            grid=(x.size(0), self.out_channels, 1)
        )
        # Division
        output = output / self.divide_by
        return output