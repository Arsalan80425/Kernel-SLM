import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for Conv2d
@triton.jit
def conv2d_kernel(
    input_ptr, weight_ptr, output_ptr,
    input_channels, output_channels, kernel_size,
    stride, padding, dilation,
    batch_size, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off_out = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    out_h = (off_out // (width * output_channels)) % height
    out_w = (off_out // output_channels) % width
    out_c = off_out % output_channels

    # Compute the input coordinates
    in_h = out_h * stride - padding
    in_w = out_w * stride - padding
    in_c = out_c

    # Initialize the output
    output = tl.zeros([BLOCK_SIZE], dtype=tl.float32)

    # Iterate over the input channels
    for in_c in range(input_channels):
        # Compute the input offset
        in_offset = (in_c * height * width + in_h * width + in_w)
        in_ptr = input_ptr + in_offset

        # Load the input value
        val = tl.load(in_ptr, mask=tl.arange(0, BLOCK_SIZE) < height * width, other=0.0)

        # Compute the weight offset
        weight_offset = (in_c * output_channels + out_c) * kernel_size * kernel_size
        weight_ptr = weight_ptr + weight_offset

        # Compute the weight values
        weight = tl.load(weight_ptr, mask=tl.arange(0, kernel_size * kernel_size) < kernel_size * kernel_size, other=0.0)

        # Compute the dot product
        output += tl.dot(val, weight)

    # Cast to the output data type
    output = tl.where(output > 0, output, 0.01 * output)
    tl.store(output_ptr + off_out, output)

# Triton kernel for LeakyReLU
@triton.jit
def leaky_relu_kernel(
    input_ptr, output_ptr,
    input_channels, output_channels, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off_out = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    out_c = off_out % output_channels
    out_h = (off_out // (width * output_channels)) % height
    out_w = (off_out // output_channels) % width

    # Compute the input offset
    in_offset = (out_c * height * width + out_h * width + out_w)
    in_ptr = input_ptr + in_offset

    # Load the input value
    val = tl.load(in_ptr, mask=tl.arange(0, BLOCK_SIZE) < height * width, other=0.0)

    # Compute the LeakyReLU
    output = tl.where(val > 0, val, 0.01 * val)

    # Store the output
    tl.store(output_ptr + off_out, output)

# Custom CUDA C++ extension for Conv2d and LeakyReLU
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void conv2d_kernel(
    const half* input, const half* weight, half* output,
    int input_channels, int output_channels, int kernel_size,
    int stride, int padding, int dilation,
    int batch_size, int height, int width
) {
    int batch = blockIdx.x;
    int out_c = blockIdx.y;
    int out_h = threadIdx.x;
    int out_w = threadIdx.y;

    int in_h = out_h * stride - padding;
    int in_w = out_w * stride - padding;

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int in_c = 0; in_c < input_channels; ++in_c) {
        int in_offset = in_c * height * width + in_h * width + in_w;
        half val = input[batch * input_channels * height * width + in_offset];
        int weight_offset = in_c * output_channels + out_c;
        weight_offset *= kernel_size * kernel_size;
        half weight = weight[weight_offset];

        acc += make_float4(val, val, val, val) * make_float4(weight, weight, weight, weight);
    }

    output[batch * output_channels * height * width + out_c * height * width + out_h * width + out_w] = __half2float(acc.x);
}

__global__ void leaky_relu_kernel(
    const half* input, half* output,
    int input_channels, int output_channels, int height, int width
) {
    int batch = blockIdx.x;
    int out_c = blockIdx.y;
    int out_h = threadIdx.x;
    int out_w = threadIdx.y;

    int in_offset = out_c * height * width + out_h * width + out_w;
    half val = input[batch * input_channels * height * width + in_offset];

    float4 output_val = make_float4(val, val, val, val);
    output_val = fmaxf(output_val, 0.01f * output_val);
    output[batch * output_channels * height * width + out_c * height * width + out_h * width + out_w] = __half2float(output_val.x);
}
"""

cuda_sources = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void conv2d_kernel(
    const half* input, const half* weight, half* output,
    int input_channels, int output_channels, int kernel_size,
    int stride, int padding, int dilation,
    int batch_size, int height, int width
) {
    int batch = blockIdx.x;
    int out_c = blockIdx.y;
    int out_h = threadIdx.x;
    int out_w = threadIdx.y;

    int in_h = out_h * stride - padding;
    int in_w = out_w * stride - padding;

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int in_c = 0; in_c < input_channels; ++in_c) {
        int in_offset = in_c * height * width + in_h * width + in_w;
        half val = input[batch * input_channels * height * width + in_offset];
        int weight_offset = in_c * output_channels + out_c;
        weight_offset *= kernel_size * kernel_size;
        half weight = weight[weight_offset];

        acc += make_float4(val, val, val, val) * make_float4(weight, weight, weight, weight);
    }

    output[batch * output_channels * height * width + out_c * height * width + out_h * width + out_w] = __half2float(acc.x);
}

__global__ void leaky_relu_kernel(
    const half* input, half* output,
    int input_channels, int output_channels, int height, int width
) {
    int batch = blockIdx.x;
    int out_c = blockIdx.y;
    int out_h = threadIdx.x;
    int out_w = threadIdx.y;

    int in_offset = out_c * height * width + out_h * width + out_w;
    half val = input[batch * input_channels * height * width + in_offset];

    float4 output_val = make_float4(val, val, val, val);
    output_val = fmaxf(output_val, 0.01f * output_val);
    output[batch * output_channels * height * width + out_c * height * width + out_h * width + out_w] = __half2float(output_val.x);
}
"""

# Load the CUDA C++ extension
conv2d_kernel_cuda = load_inline(
    name="conv2d_kernel",
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    functions=["conv2d_kernel", "leaky_relu_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, divisor):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.divisor = divisor

    def forward(self, x):
        # Conv2d
        batch_size, in_channels, height, width = x.shape
        output_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = 1
        padding = (kernel_size - 1) // 2
        dilation = 1

        # Allocate output
        output = torch.empty_like(x)

        # Launch Conv2d kernel
        grid = (batch_size, output_channels)
        conv2d_kernel_cuda(
            input=x, weight=self.weight, output=output,
            input_channels=in_channels, output_channels=output_channels, kernel_size=kernel_size,
            stride=stride, padding=padding, dilation=dilation,
            batch_size=batch_size, height=height, width=width,
            grid=grid
        )

        # Divide by divisor
        output /= self.divisor

        # LeakyReLU
        grid = (batch_size, output_channels)
        leaky_relu_kernel_cuda(
            input=output, output=output,
            input_channels=output_channels, output_channels=output_channels, height=height, width=width,
            grid=grid
        )

        return output