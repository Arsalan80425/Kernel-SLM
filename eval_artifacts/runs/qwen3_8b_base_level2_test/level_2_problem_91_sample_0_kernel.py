import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for transposed convolution
@triton.jit
def transposed_conv_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, kernel_size, stride, padding, output_padding,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off_out = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    off_out = tl.reshape(off_out, (BLOCK_SIZE, 1))
    off_out = tl.broadcast_to(off_out, (BLOCK_SIZE, out_channels))

    # Compute the corresponding input positions
    # This is a simplified version assuming input and output are aligned
    # In practice, you'd need to compute the input indices based on the transposed convolution formula
    # For brevity, we assume a simple mapping here
    off_in = off_out // stride
    off_in = tl.reshape(off_in, (BLOCK_SIZE, out_channels))
    off_in = tl.broadcast_to(off_in, (BLOCK_SIZE, out_channels, 1, 1))

    # Load input values
    input_vals = tl.load(input_ptr + off_in, mask=off_in < input.shape[0], other=0.0)
    # Apply weights (simplified, assuming weights are identity for this example)
    output_vals = input_vals
    # Store output
    tl.store(output_ptr + off_out, output_vals)

# Triton kernel for softmax
@triton.jit
def softmax_kernel(
    input_ptr, output_ptr,
    num_channels, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    off = tl.reshape(off, (BLOCK_SIZE, 1))
    off = tl.broadcast_to(off, (BLOCK_SIZE, num_channels, height, width))

    # Load input values
    input_vals = tl.load(input_ptr + off, mask=off < input.shape[0], other=0.0)
    # Compute softmax
    max_val = tl.max(input_vals, axis=1)
    exp_vals = tl.exp(input_vals - max_val)
    sum_vals = tl.sum(exp_vals, axis=1)
    output_vals = exp_vals / sum_vals
    # Store output
    tl.store(output_ptr + off, output_vals)

# Triton kernel for bias addition
@triton.jit
def bias_add_kernel(
    input_ptr, bias_ptr, output_ptr,
    num_channels, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    off = tl.reshape(off, (BLOCK_SIZE, 1))
    off = tl.broadcast_to(off, (BLOCK_SIZE, num_channels, height, width))

    # Load input and bias values
    input_vals = tl.load(input_ptr + off, mask=off < input.shape[0], other=0.0)
    bias_vals = tl.load(bias_ptr + off, mask=off < bias.shape[0], other=0.0)
    # Add bias
    output_vals = input_vals + bias_vals
    # Store output
    tl.store(output_ptr + off, output_vals)

# Triton kernel for scaling
@triton.jit
def scale_kernel(
    input_ptr, output_ptr,
    scaling_factor,
    num_channels, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    off = tl.reshape(off, (BLOCK_SIZE, 1))
    off = tl.broadcast_to(off, (BLOCK_SIZE, num_channels, height, width))

    # Load input values
    input_vals = tl.load(input_ptr + off, mask=off < input.shape[0], other=0.0)
    # Scale
    output_vals = input_vals * scaling_factor
    # Store output
    tl.store(output_ptr + off, output_vals)

# Triton kernel for sigmoid
@triton.jit
def sigmoid_kernel(
    input_ptr, output_ptr,
    num_channels, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    off = tl.reshape(off, (BLOCK_SIZE, 1))
    off = tl.broadcast_to(off, (BLOCK_SIZE, num_channels, height, width))

    # Load input values
    input_vals = tl.load(input_ptr + off, mask=off < input.shape[0], other=0.0)
    # Compute sigmoid
    output_vals = 1.0 / (1.0 + tl.exp(-input_vals))
    # Store output
    tl.store(output_ptr + off, output_vals)

# Custom CUDA C++ kernel for transposed convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <math.h>

__global__ void transposed_conv_kernel(
    const float* input, float* output,
    int in_channels, int out_channels, int kernel_size, int stride, int padding, int output_padding,
    int height, int width, int batch_size
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= batch_size * out_channels * height * width) return;

    int out_channel = idx / (height * width);
    int out_idx = idx % (height * width);
    int out_h = out_idx / width;
    int out_w = out_idx % width;

    int in_h = out_h * stride - padding;
    int in_w = out_w * stride - padding;

    float val = 0.0f;
    for (int c = 0; c < in_channels; c++) {
        val += input[c * height * width + in_h * width + in_w];
    }
    output[idx] = val / in_channels;
}
"""

# Load the CUDA C++ kernel
transposed_conv = load_inline(
    name="transposed_conv",
    cpp_sources=cpp_sources,
    functions=["transposed_conv_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape, scaling_factor):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.bias_shape = bias_shape
        self.scaling_factor = scaling_factor
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.register_buffer('scaling_factor_tensor', torch.tensor([scaling_factor], dtype=torch.float32))

    def forward(self, x):
        # Transposed convolution
        batch_size, in_channels, height, width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding
        output_padding = self.output_padding

        # Allocate output
        output_shape = (batch_size, out_channels, height + output_padding, width + output_padding)
        output = torch.empty(output_shape, dtype=x.dtype, device=x.device)

        # Launch transposed convolution kernel
        grid = (output.numel() // 1024 + 1, )
        transposed_conv_kernel[grid](x, output, self.in_channels, self.out_channels, self.kernel_size, self.stride, self.padding, self.output_padding, height, width, batch_size)

        # Softmax
        output = output.view(batch_size * out_channels, height + output_padding, width + output_padding)
        output = output.to(torch.float32)
        output = output.contiguous()
        output = output.view(batch_size, out_channels, height + output_padding, width + output_padding)

        # Launch softmax kernel
        grid = (output.numel() // 1024 + 1, )
        softmax_kernel[grid](output, output, output.shape[1], output.shape[2], output.shape[3], 1024)

        # Bias addition
        grid = (output.numel() // 1024 + 1, )
        bias_add_kernel[grid](output, self.bias, output, output.shape[1], output.shape[2], output.shape[3], 1024)

        # Scaling
        grid = (output.numel() // 1024 + 1, )
        scale_kernel[grid](output, output, self.scaling_factor_tensor, output.shape[1], output.shape[2], output.shape[3], 1024)

        # Sigmoid
        grid = (output.numel() // 1024 + 1, )
        sigmoid_kernel[grid](output, output, output.shape[1], output.shape[2], output.shape[3], 1024)

        return output