import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl

# Triton kernel for Max Pooling 2D
@triton.jit
def max_pool_kernel(
    input_ptr, output_ptr,
    kernel_size, stride, padding, dilation,
    batch, channels, height, width,
    num_elements,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    num_blocks = tl.num_programs(0)
    block_idx = pid // num_elements
    block_idx %= num_blocks
    block_idx = block_idx * GROUP_SIZE
    block_idx = block_idx + tl.program_id(1)

    # Compute the position in the input and output
    input_pos = block_idx
    output_pos = block_idx

    # Compute the offset in the input and output
    input_offset = input_pos
    output_offset = output_pos

    # Compute the input and output dimensions
    input_h = height
    input_w = width
    output_h = (input_h + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
    output_w = (input_w + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1

    # Compute the start and end indices for the current block
    start_h = (input_h + padding - dilation * (kernel_size - 1) - 1) // stride * stride
    start_w = (input_w + padding - dilation * (kernel_size - 1) - 1) // stride * stride
    end_h = start_h + kernel_size * stride
    end_w = start_w + kernel_size * stride

    # Compute the output indices
    output_h_start = (start_h + padding) // stride
    output_w_start = (start_w + padding) // stride

    # Compute the input and output strides
    input_strides = (channels * input_h * input_w, input_h * input_w, input_w, 1)
    output_strides = (channels * output_h * output_w, output_h * output_w, output_w, 1)

    # Compute the input and output positions
    input_pos = block_idx
    output_pos = block_idx

    # Compute the input and output indices
    input_idx = input_pos
    output_idx = output_pos

    # Compute the input and output values
    input_val = tl.load(input_ptr + input_idx)
    output_val = tl.load(output_ptr + output_idx)

    # Compute the maximum value
    max_val = tl.max(input_val)

    # Store the maximum value
    tl.store(output_ptr + output_idx, max_val)

# Triton kernel launcher
def max_pool_launcher(input, output, kernel_size, stride, padding, dilation):
    batch, channels, height, width = input.shape
    output_h = (height + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
    output_w = (width + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
    output_shape = (batch, channels, output_h, output_w)

    # Compute the number of elements
    num_elements = batch * channels * output_h * output_w

    # Compute the number of blocks
    num_blocks = (num_elements + 128 - 1) // 128

    # Launch the kernel
    grid = (num_blocks, 1)
    max_pool_kernel[grid](input, output, kernel_size, stride, padding, dilation, batch, channels, height, width, num_elements, 128, 1)

# Custom CUDA C++ kernel for Max Pooling 2D
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <stdio.h>

__global__ void max_pool_kernel(
    const float* input,
    float* output,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int batch,
    int channels,
    int height,
    int width,
    int num_elements
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= num_elements) return;

    int batch_idx = idx / (channels * height * width);
    int channel_idx = (idx / (height * width)) % channels;
    int h_idx = (idx / width) % height;
    int w_idx = idx % width;

    int output_h = (height + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int output_w = (width + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    int output_idx = batch_idx * channels * output_h * output_w + channel_idx * output_h * output_w;
    int output_h_idx = (h_idx + padding) / stride;
    int output_w_idx = (w_idx + padding) / stride;

    int max_val = -INFINITY;
    for (int i = 0; i < kernel_size; i++) {
        for (int j = 0; j < kernel_size; j++) {
            int h = h_idx + i * dilation;
            int w = w_idx + j * dilation;
            if (h >= 0 && h < height && w >= 0 && w < width) {
                int input_idx = batch_idx * channels * height * width + channel_idx * height * width + h * width + w;
                float val = input[input_idx];
                if (val > max_val) {
                    max_val = val;
                }
            }
        }
    }

    output[output_idx + output_h_idx * output_w + output_w_idx] = max_val;
}
"""

# Load the CUDA C++ kernel
model_new = load_inline(
    name="model_new",
    cpp_sources=cpp_sources,
    functions=["max_pool_kernel"],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int, dilation: int):
        super(ModelNew, self).__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        output_h = (height + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1
        output_w = (width + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1
        output_shape = (batch, channels, output_h, output_w)

        output = torch.empty(output_shape, dtype=x.dtype, device=x.device)

        # Launch the CUDA C++ kernel
        model_new.max_pool_kernel(
            input=x,
            output=output,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            batch=batch,
            channels=channels,
            height=height,
            width=width,
            num_elements=batch * channels * output_h * output_w
        )

        return output