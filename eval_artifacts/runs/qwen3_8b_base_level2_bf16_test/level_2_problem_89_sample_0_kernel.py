import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for ConvTranspose3d
@triton.jit
def conv_transpose3d_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, kernel_size, stride, padding, output_padding,
    BLOCK_SIZE: tl.constexpr,
    num_blocks: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    block_idx = pid // num_blocks
    block_idx %= num_blocks
    block_idx = block_idx * BLOCK_SIZE
    block_idx = block_idx + tl.program_id(1) * BLOCK_SIZE

    # Compute the position in the input
    input_pos = block_idx
    output_pos = block_idx

    # Compute the output shape
    out_depth = (input_pos + 2 * padding - kernel_size + output_padding) // stride + 1
    out_height = (input_pos + 2 * padding - kernel_size + output_padding) // stride + 1
    out_width = (input_pos + 2 * padding - kernel_size + output_padding) // stride + 1

    # Compute the input shape
    in_depth = (output_pos - 2 * padding + kernel_size - output_padding) // stride + 1
    in_height = (output_pos - 2 * padding + kernel_size - output_padding) // stride + 1
    in_width = (output_pos - 2 * padding + kernel_size - output_padding) // stride + 1

    # Compute the input and output indices
    input_idx = input_pos
    output_idx = output_pos

    # Compute the input and output values
    input_val = tl.load(input_ptr + input_idx)
    output_val = tl.load(output_ptr + output_idx)

    # Compute the output value
    output_val = input_val * output_val

    # Store the output value
    tl.store(output_ptr + output_idx, output_val)

# Triton kernel for MaxPool3d
@triton.jit
def max_pool3d_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, kernel_size, stride, padding,
    BLOCK_SIZE: tl.constexpr,
    num_blocks: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    block_idx = pid // num_blocks
    block_idx %= num_blocks
    block_idx = block_idx * BLOCK_SIZE
    block_idx = block_idx + tl.program_id(1) * BLOCK_SIZE

    # Compute the position in the input
    input_pos = block_idx
    output_pos = block_idx

    # Compute the input and output values
    input_val = tl.load(input_ptr + input_pos)
    output_val = tl.load(output_ptr + output_pos)

    # Compute the output value
    output_val = tl.max(input_val, output_val)

    # Store the output value
    tl.store(output_ptr + output_pos, output_val)

# Triton kernel for Softmax
@triton.jit
def softmax_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels,
    BLOCK_SIZE: tl.constexpr,
    num_blocks: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    block_idx = pid // num_blocks
    block_idx %= num_blocks
    block_idx = block_idx * BLOCK_SIZE
    block_idx = block_idx + tl.program_id(1) * BLOCK_SIZE

    # Compute the position in the input
    input_pos = block_idx
    output_pos = block_idx

    # Compute the input and output values
    input_val = tl.load(input_ptr + input_pos)
    output_val = tl.load(output_ptr + output_pos)

    # Compute the output value
    output_val = tl.exp(input_val - output_val)

    # Store the output value
    tl.store(output_ptr + output_pos, output_val)

# Triton kernel for Subtract
@triton.jit
def subtract_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels,
    subtract_val,
    BLOCK_SIZE: tl.constexpr,
    num_blocks: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    block_idx = pid // num_blocks
    block_idx %= num_blocks
    block_idx = block_idx * BLOCK_SIZE
    block_idx = block_idx + tl.program_id(1) * BLOCK_SIZE

    # Compute the position in the input
    input_pos = block_idx
    output_pos = block_idx

    # Compute the input and output values
    input_val = tl.load(input_ptr + input_pos)
    output_val = tl.load(output_ptr + output_pos)

    # Compute the output value
    output_val = input_val - subtract_val

    # Store the output value
    tl.store(output_ptr + output_pos, output_val)

# Triton kernel for Swish
@triton.jit
def swish_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels,
    BLOCK_SIZE: tl.constexpr,
    num_blocks: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    block_idx = pid // num_blocks
    block_idx %= num_blocks
    block_idx = block_idx * BLOCK_SIZE
    block_idx = block_idx + tl.program_id(1) * BLOCK_SIZE

    # Compute the position in the input
    input_pos = block_idx
    output_pos = block_idx

    # Compute the input and output values
    input_val = tl.load(input_ptr + input_pos)
    output_val = tl.load(output_ptr + output_pos)

    # Compute the output value
    output_val = input_val * tl.sigmoid(input_val)

    # Store the output value
    tl.store(output_ptr + output_pos, output_val)

# Triton kernel for Max
@triton.jit
def max_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels,
    BLOCK_SIZE: tl.constexpr,
    num_blocks: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    block_idx = pid // num_blocks
    block_idx %= num_blocks
    block_idx = block_idx * BLOCK_SIZE
    block_idx = block_idx + tl.program_id(1) * BLOCK_SIZE

    # Compute the position in the input
    input_pos = block_idx
    output_pos = block_idx

    # Compute the input and output values
    input_val = tl.load(input_ptr + input_pos)
    output_val = tl.load(output_ptr + output_pos)

    # Compute the output value
    output_val = tl.max(input_val, output_val)

    # Store the output value
    tl.store(output_ptr + output_pos, output_val)

# Custom CUDA C++ extension for ConvTranspose3d
cpp_sources = """
#include <cuda_runtime.h>
#include <cublas_v2.h>

__global__ void conv_transpose3d_kernel(
    const float* input, float* output,
    int in_channels, int out_channels, int kernel_size, int stride, int padding, int output_padding,
    int num_blocks, int block_size
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int block_idx = pid / num_blocks;
    block_idx %= num_blocks;
    block_idx = block_idx * block_size;
    block_idx = block_idx + threadIdx.y * block_size;

    int input_pos = block_idx;
    int output_pos = block_idx;

    int out_depth = (input_pos + 2 * padding - kernel_size + output_padding) / stride + 1;
    int out_height = (input_pos + 2 * padding - kernel_size + output_padding) / stride + 1;
    int out_width = (input_pos + 2 * padding - kernel_size + output_padding) / stride + 1;

    int in_depth = (output_pos - 2 * padding + kernel_size - output_padding) / stride + 1;
    int in_height = (output_pos - 2 * padding + kernel_size - output_padding) / stride + 1;
    int in_width = (output_pos - 2 * padding + kernel_size - output_padding) / stride + 1;

    float input_val = input[input_pos];
    float output_val = output[output_pos];

    output_val = input_val * output_val;

    output[output_pos] = output_val;
}
"""

cuda_sources = """
#include <cuda_runtime.h>
#include <cublas_v2.h>

__global__ void max_pool3d_kernel(
    const float* input, float* output,
    int in_channels, int out_channels, int kernel_size, int stride, int padding,
    int num_blocks, int block_size
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int block_idx = pid / num_blocks;
    block_idx %= num_blocks;
    block_idx = block_idx * block_size;
    block_idx = block_idx + threadIdx.y * block_size;

    int input_pos = block_idx;
    int output_pos = block_idx;

    float input_val = input[input_pos];
    float output_val = output[output_pos];

    output_val = fmaxf(input_val, output_val);

    output[output_pos] = output_val;
}
"""

# Load the CUDA C++ extension
model_new = load_inline(
    name="model_new",
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    functions=["conv_transpose3d_kernel", "max_pool3d_kernel"],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, pool_kernel_size, pool_stride, pool_padding):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.pool_kernel_size = pool_kernel_size
        self.pool_stride = pool_stride
        self.pool_padding = pool_padding
        self.subtract = nn.Parameter(torch.randn(out_channels).bfloat16())

    def forward(self, x):
        # ConvTranspose3d
        x = x.bfloat16()
        x = x.contiguous()
        x = model_new.conv_transpose3d_kernel(
            input=x,
            output=x,
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            output_padding=self.output_padding,
            num_blocks=1,
            block_size=x.shape[0] * x.shape[1] * x.shape[2] * x.shape[3] * x.shape[4]
        )
        x = x.float()

        # MaxPool3d
        x = x.contiguous()
        x = model_new.max_pool3d_kernel(
            input=x,
            output=x,
            in_channels=self.out_channels,
            out_channels=self.out_channels,
            kernel_size=self.pool_kernel_size,
            stride=self.pool_stride,
            padding=self.pool_padding,
            num_blocks=1,
            block_size=x.shape[0] * x.shape[1] * x.shape[2] * x.shape[3] * x.shape[4]
        )
        x = x.bfloat16()

        # Softmax
        x = x.contiguous()
        x = torch.softmax(x, dim=1)

        # Subtract
        x = x - self.subtract.view(1, -1, 1, 1, 1)

        # Swish
        x = torch.sigmoid(x) * x

        # Max
        x = torch.max(x, dim=1)[0]

        return x