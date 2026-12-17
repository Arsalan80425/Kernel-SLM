import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 2D convolution
@triton.jit
def conv2d_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, kernel_size,
    stride, padding, dilation,
    batch_size, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off_out = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    out_h = (off_out // (width * out_channels)) % height
    out_w = (off_out // out_channels) % width
    out_c = off_out % out_channels

    # Compute the corresponding input position
    in_h = out_h * stride - padding
    in_w = out_w * stride - padding
    in_c = out_c

    # Initialize output
    output = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    # Iterate over input channels
    for in_c in range(in_channels):
        # Compute the input offset
        in_offset = (in_c * height * width + in_h * width + in_w)
        in_ptr = input_ptr + in_offset

        # Load the input value
        val = tl.load(in_ptr, mask=tl.arange(0, BLOCK_SIZE) < (height * width), other=0.0)

        # Accumulate into output
        output += val

    # Store the output
    tl.store(output_ptr + off_out, output)

# Custom CUDA C++ kernel for 2D convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <stdio.h>

__global__ void conv2d_kernel(
    const float* input,
    float* output,
    int in_channels, int out_channels, int kernel_size,
    int stride, int padding, int dilation,
    int batch_size, int height, int width
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= batch_size * height * width * out_channels) return;

    int out_c = idx % out_channels;
    int out_w = (idx / out_channels) % width;
    int out_h = (idx / (out_channels * width)) % height;
    int batch_idx = idx / (out_channels * width * height);

    float val = 0.0f;
    for (int in_c = 0; in_c < in_channels; ++in_c) {
        int in_h = out_h * stride - padding;
        int in_w = out_w * stride - padding;
        int in_offset = in_c * height * width + in_h * width + in_w;
        val += input[batch_idx * in_channels * height * width + in_offset];
    }
    output[idx] = val;
}
"""

# Load the CUDA C++ kernel
conv2d_cuda = load_inline(
    name="conv2d_cuda",
    cpp_sources=cpp_sources,
    cuda_sources=[],
    functions=["conv2d_kernel"],
    verbose=False
)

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, in_channels, height, width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding
        dilation = self.dilation

        # Compute output dimensions
        out_h = (height + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
        out_w = (width + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1

        # Allocate output tensor
        output = torch.empty(batch_size, out_channels, out_h, out_w, device=x.device, dtype=x.dtype)

        # Launch Triton kernel
        grid = (batch_size * out_channels * out_h * out_w + 255) // 256
        conv2d_kernel[grid, 256](
            x, output,
            self.in_channels, self.out_channels, self.kernel_size,
            self.stride, self.padding, self.dilation,
            batch_size, height, width,
            BLOCK_SIZE=256
        )

        return output