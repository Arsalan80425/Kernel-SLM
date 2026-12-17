import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl

# Triton kernel for 1D convolution
@triton.jit
def conv1d_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, kernel_size,
    stride, padding, dilation,
    batch_size, length, out_length,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    dtype: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < out_length

    # Compute the input indices
    input_idx = offset + tl.arange(0, GROUP_SIZE) * in_channels
    input_idx = input_idx + tl.arange(0, kernel_size) * dilation
    input_idx = input_idx + tl.arange(0, GROUP_SIZE) * in_channels * out_length
    input_idx = input_idx + tl.arange(0, batch_size) * in_channels * out_length * length

    # Load input values
    input_vals = tl.load(input_ptr + input_idx, mask=mask, other=0.0)

    # Compute the output values
    output_vals = tl.sum(input_vals, axis=1)

    # Store output values
    output_idx = offset + tl.arange(0, GROUP_SIZE) * out_channels
    output_idx = output_idx + tl.arange(0, batch_size) * out_channels * out_length
    tl.store(output_ptr + output_idx, output_vals, mask=mask)

# Triton kernel launcher
def conv1d_launcher(
    input, output,
    in_channels, out_channels, kernel_size,
    stride, padding, dilation,
    batch_size, length, out_length,
    dtype
):
    # Compute grid size
    grid = (triton.cdiv(out_length, 128),)
    conv1d_kernel[grid](
        input, output,
        in_channels, out_channels, kernel_size,
        stride, padding, dilation,
        batch_size, length, out_length,
        128, 1,
        dtype
    )

# Custom CUDA C++ kernel for 1D convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_profiler_api.h>

__global__ void conv1d_kernel(
    const float* input,
    float* output,
    int in_channels, int out_channels, int kernel_size,
    int stride, int padding, int dilation,
    int batch_size, int length, int out_length
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int offset = pid * 128 + threadIdx.x;
    if (offset >= out_length) return;

    int group = offset / in_channels;
    int channel = offset % in_channels;
    int out_channel = group % out_channels;
    int batch = group / out_channels;

    float sum = 0.0f;
    for (int i = 0; i < kernel_size; ++i) {
        int in_pos = (batch * length + (offset - i * dilation)) * in_channels + channel;
        sum += input[in_pos];
    }

    int out_pos = (batch * out_length + offset / in_channels) * out_channels + out_channel;
    output[out_pos] = sum;
}
"""

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.bias = bias

        # Compute output length
        self.out_length = (length - (kernel_size - 1) * dilation + 2 * padding) // stride

        # Register Triton kernel
        self.conv1d_kernel = conv1d_launcher

        # Register CUDA C++ kernel
        self.cpp_kernel = load_inline(
            name="conv1d_kernel",
            cpp_sources=cpp_sources,
            cuda_sources="",
            functions=["conv1d_kernel"],
            verbose=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, in_channels, length = x.shape
        out_length = (length - (self.kernel_size - 1) * self.dilation + 2 * self.padding) // self.stride

        # Allocate output tensor
        output = torch.empty((batch_size, self.out_channels, out_length), dtype=x.dtype, device=x.device)

        # Launch Triton kernel
        self.conv1d_kernel(
            input=x,
            output=output,
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            batch_size=batch_size,
            length=length,
            out_length=out_length,
            dtype=x.dtype
        )

        return output