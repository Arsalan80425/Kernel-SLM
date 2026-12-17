import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl

# Triton kernel for Conv2d with HardSwish and ReLU
@triton.jit
def conv2d_hardswish_relu_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, kernel_size,
    stride, padding, dilation,
    batch_size, height, width,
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
    off_oc = tl.arange(0, BLOCK_SIZE)

    # Compute the output indices
    h = off_h + tl.arange(0, BLOCK_SIZE)
    w = off_w + tl.arange(0, BLOCK_SIZE)
    c = off_c + tl.arange(0, BLOCK_SIZE)
    oc = off_oc + tl.arange(0, BLOCK_SIZE)

    # Compute the input indices
    h_in = h + (tl.arange(0, BLOCK_SIZE) * stride)
    w_in = w + (tl.arange(0, BLOCK_SIZE) * stride)
    c_in = c + tl.arange(0, BLOCK_SIZE)

    # Compute the input offset
    input_offset = (off_b * in_channels * height * width) + (c_in * height * width) + (h_in * width) + w_in
    input_offset = input_offset + (tl.arange(0, BLOCK_SIZE) * height * width)

    # Compute the output offset
    output_offset = (off_b * out_channels * height * width) + (oc * height * width) + (h * width) + w

    # Load input values
    input_vals = tl.load(input_ptr + input_offset, mask=tl.arange(0, BLOCK_SIZE) < height, other=0.0)

    # Compute the convolution
    conv_vals = tl.sum(input_vals * tl.arange(0, BLOCK_SIZE), axis=1)

    # Apply HardSwish
    hardswish_vals = tl.where(conv_vals < -3, -3, tl.where(conv_vals > 3, 3, conv_vals * (1 + (conv_vals + 3) / 6)))

    # Apply ReLU
    output_vals = tl.maximum(hardswish_vals, 0.0)

    # Store output values
    tl.store(output_ptr + output_offset, output_vals, mask=tl.arange(0, BLOCK_SIZE) < height)

# Triton kernel launcher
def conv2d_hardswish_relu_triton(input, output, in_channels, out_channels, kernel_size, stride, padding, dilation):
    # Compute the grid size
    grid = (triton.cdiv(input.shape[0], 128),)
    conv2d_hardswish_relu_kernel[grid](
        input, output,
        in_channels, out_channels, kernel_size,
        stride, padding, dilation,
        input.shape[0], input.shape[2], input.shape[3],
        BLOCK_SIZE=128
    )

# CUDA C++ kernel for Conv2d with HardSwish and ReLU
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <math_constants.h>

__global__ void conv2d_hardswish_relu_cuda(
    const float* input,
    float* output,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int batch_size,
    int height,
    int width
) {
    int b = blockIdx.x;
    int oc = threadIdx.x;
    int h = threadIdx.y;
    int w = threadIdx.z;

    int oc_start = oc * blockDim.y * blockDim.z;
    int oc_end = oc_start + blockDim.y * blockDim.z;

    int h_start = h * blockDim.x;
    int h_end = h_start + blockDim.x;

    int w_start = w * blockDim.y;
    int w_end = w_start + blockDim.y;

    int c_start = threadIdx.x;
    int c_end = c_start + blockDim.x;

    int h_in_start = h_start * stride;
    int w_in_start = w_start * stride;

    int h_in_end = h_in_start + kernel_size;
    int w_in_end = w_in_start + kernel_size;

    int c_in_start = c_start;
    int c_in_end = c_in_start + kernel_size;

    float sum = 0.0f;
    for (int b_idx = 0; b_idx < batch_size; ++b_idx) {
        for (int oc_idx = 0; oc_idx < out_channels; ++oc_idx) {
            for (int h_idx = 0; h_idx < height; ++h_idx) {
                for (int w_idx = 0; w_idx < width; ++w_idx) {
                    float val = 0.0f;
                    for (int c_idx = 0; c_idx < in_channels; ++c_idx) {
                        int in_h = h_idx + (c_idx * dilation) - padding;
                        int in_w = w_idx + (c_idx * dilation) - padding;
                        if (in_h >= 0 && in_h < height && in_w >= 0 && in_w < width) {
                            val += input[b_idx * in_channels * height * width + c_idx * height * width + in_h * width + in_w];
                        }
                    }
                    val = fmaxf(val, -3.0f);
                    val = fminf(val, 3.0f);
                    val = val * (1.0f + (val + 3.0f) / 6.0f);
                    val = fmaxf(val, 0.0f);
                    output[b_idx * out_channels * height * width + oc_idx * height * width + h_idx * width + w_idx] = val;
                }
            }
        }
    }
}
"""

# Load the CUDA C++ kernel
conv2d_hardswish_relu_cuda = load_inline(
    name="conv2d_hardswish_relu_cuda",
    cpp_sources=cpp_sources,
    functions=["conv2d_hardswish_relu_cuda"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = 1
        self.padding = 1
        self.dilation = 1

    def forward(self, x):
        # Allocate output tensor
        output = torch.empty_like(x)

        # Launch Triton kernel
        conv2d_hardswish_relu_triton(x, output, self.in_channels, self.out_channels, self.kernel_size, self.stride, self.padding, self.dilation)

        return output