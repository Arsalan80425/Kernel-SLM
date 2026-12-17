import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for transposed convolution
@triton.jit
def conv_transpose_kernel(
    input_ptr, output_ptr, weight_ptr, bias_ptr,
    in_channels, out_channels, kernel_size,
    stride, padding, dilation,
    batch_size, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    o_h = offset // (width * out_channels)
    o_w = (offset // out_channels) % width
    o_c = offset % out_channels

    # Compute input indices
    i_h = (o_h * stride) - padding
    i_w = (o_w * stride) - padding
    i_c = o_c

    # Initialize output
    output = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    # Iterate over input channels
    for i_c in range(in_channels):
        # Compute input indices for this channel
        i_h = (o_h * stride) - padding
        i_w = (o_w * stride) - padding
        i_c = i_c

        # Load input
        input_val = tl.load(input_ptr + (i_c * height * width) + i_h * width + i_w)

        # Load weight
        weight_val = tl.load(weight_ptr + (i_c * out_channels) + o_c)

        # Multiply and accumulate
        output += input_val * weight_val

    # Add bias
    bias_val = tl.load(bias_ptr + o_c)
    output += bias_val

    # Store output
    tl.store(output_ptr + offset, output)

# Triton kernel for global average pooling
@triton.jit
def avg_pool_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, height, width,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    o_c = offset % out_channels
    o_h = (offset // out_channels) // width
    o_w = (offset // out_channels) % width

    # Initialize output
    output = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    # Iterate over input channels
    for i_c in range(in_channels):
        # Compute input indices
        i_h = o_h
        i_w = o_w

        # Load input
        input_val = tl.load(input_ptr + (i_c * height * width) + i_h * width + i_w)

        # Accumulate
        output += input_val

    # Average
    output /= (height * width)

    # Store output
    tl.store(output_ptr + offset, output)

# Triton kernel for log-sum-exp
@triton.jit
def logsumexp_kernel(
    input_ptr, output_ptr,
    in_channels, height, width,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    o_c = offset % in_channels
    o_h = (offset // in_channels) // width
    o_w = (offset // in_channels) % width

    # Initialize max and sum
    max_val = -float('inf')
    sum_val = 0.0

    # Iterate over input
    for i_h in range(height):
        for i_w in range(width):
            input_val = tl.load(input_ptr + (o_c * height * width) + i_h * width + i_w)
            if input_val > max_val:
                max_val = input_val
            sum_val += tl.exp(input_val - max_val)

    # Compute log-sum-exp
    output = max_val + tl.math.log(sum_val)

    # Store output
    tl.store(output_ptr + offset, output)

# Triton kernel for sum
@triton.jit
def sum_kernel(
    input_ptr, output_ptr,
    in_channels, height, width,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    o_c = offset % in_channels
    o_h = (offset // in_channels) // width
    o_w = (offset // in_channels) % width

    # Initialize sum
    sum_val = 0.0

    # Iterate over input
    for i_h in range(height):
        for i_w in range(width):
            input_val = tl.load(input_ptr + (o_c * height * width) + i_h * width + i_w)
            sum_val += input_val

    # Store output
    tl.store(output_ptr + offset, sum_val)

# Triton kernel for multiplication
@triton.jit
def mul_kernel(
    input_ptr, output_ptr,
    in_channels, height, width,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    o_c = offset % in_channels
    o_h = (offset // in_channels) // width
    o_w = (offset // in_channels) % width

    # Load input
    input_val = tl.load(input_ptr + (o_c * height * width) + o_h * width + o_w)

    # Multiply
    output = input_val * 10.0

    # Store output
    tl.store(output_ptr + offset, output)

# Custom CUDA C++ kernel for transposed convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <math_constants.h>

__global__ void conv_transpose_kernel(
    const float* input, float* output, const float* weight, const float* bias,
    int in_channels, int out_channels, int kernel_size,
    int stride, int padding, int dilation,
    int batch_size, int height, int width)
{
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int offset = pid;
    int o_h = offset / (width * out_channels);
    int o_w = (offset / out_channels) % width;
    int o_c = offset % out_channels;

    float output_val = 0.0f;

    for (int i_c = 0; i_c < in_channels; ++i_c) {
        int i_h = o_h * stride - padding;
        int i_w = o_w * stride - padding;
        float input_val = input[i_c * height * width + i_h * width + i_w];
        float weight_val = weight[i_c * out_channels + o_c];
        output_val += input_val * weight_val;
    }

    float bias_val = bias[o_c];
    output_val += bias_val;

    output[offset] = output_val;
}
"""

# Load the CUDA C++ kernel
conv_transpose_kernel_cuda = load_inline(
    name="conv_transpose_kernel",
    cpp_sources=cpp_sources,
    cuda_sources=[],
    functions=["conv_transpose_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.bias_shape = bias_shape

        # Register custom kernels
        self.conv_transpose_kernel = conv_transpose_kernel_cuda
        self.avg_pool_kernel = avg_pool_kernel
        self.logsumexp_kernel = logsumexp_kernel
        self.sum_kernel = sum_kernel
        self.mul_kernel = mul_kernel

    def forward(self, x):
        # Transposed convolution
        batch_size, in_channels, height, width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = 2
        padding = 1
        dilation = 1

        # Allocate output
        output_shape = (batch_size, out_channels, height * stride, width * stride)
        output = torch.empty(output_shape, dtype=x.dtype, device=x.device)

        # Launch transposed convolution kernel
        grid = (output_shape[0] * output_shape[1] * output_shape[2] * output_shape[3] + 255) // 256
        self.conv_transpose_kernel(
            grid=grid,
            block=(256, 1, 1),
            args=[
                x.data_ptr(), output.data_ptr(), None, None,
                in_channels, out_channels, kernel_size,
                stride, padding, dilation,
                batch_size, height, width
            ],
            stream=torch.cuda.current_stream()
        )

        # Global average pooling
        output_shape = (batch_size, out_channels, 1, 1)
        output = output.view(batch_size, out_channels, -1)
        output = output.mean(dim=2, keepdim=True)

        # Add bias
        output += self.bias

        # Log-sum-exp
        output_shape = (batch_size, out_channels, 1, 1)
        output = output.view(batch_size, out_channels, -1)
        output = output.logsumexp(dim=1, keepdim=True)

        # Sum
        output = output.sum(dim=(2, 3))

        # Multiply by 10
        output *= 10.0

        return output