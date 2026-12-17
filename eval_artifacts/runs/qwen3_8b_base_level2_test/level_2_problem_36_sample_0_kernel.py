import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for ConvTranspose2d
@triton.jit
def conv_transpose_kernel(
    in_ptr, out_ptr,
    in_channels, out_channels, kernel_size, stride, padding, output_padding,
    batch_size, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    out_h = offset // (width * out_channels)
    out_w = (offset // out_channels) % width
    out_c = offset % out_channels

    # Compute the input indices
    in_h = (out_h * stride) - output_padding
    in_w = out_w * stride
    in_c = out_c

    # Compute the input range
    in_h_start = max(0, in_h - padding)
    in_h_end = min(in_h + padding, height - 1)
    in_w_start = max(0, in_w - padding)
    in_w_end = min(in_w + padding, width - 1)

    # Initialize output
    out_val = 0.0
    for in_h_idx in range(in_h_start, in_h_end + 1):
        for in_w_idx in range(in_w_start, in_w_end + 1):
            in_offset = (in_c * height * width + in_h_idx * width + in_w_idx)
            in_val = tl.load(in_ptr + in_offset)
            out_val += in_val

    # Store the result
    out_offset = (out_c * batch_size * height * width + out_h * width * batch_size + out_w * batch_size + pid)
    tl.store(out_ptr + out_offset, out_val)

# Triton kernel for min operation along channel dimension
@triton.jit
def min_channel_kernel(
    in_ptr, out_ptr,
    batch_size, height, width,
    out_channels,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    batch_idx = offset // (height * width)
    h_idx = (offset // width) % height
    w_idx = offset % width
    in_offset = (batch_idx * height * width + h_idx * width + w_idx)
    in_val = tl.load(in_ptr + in_offset)
    out_val = tl.min(in_val, tl.load(in_ptr + in_offset + out_channels * height * width))
    tl.store(out_ptr + in_offset, out_val)

# Triton kernel for sum operation along height dimension
@triton.jit
def sum_height_kernel(
    in_ptr, out_ptr,
    batch_size, width, out_channels,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    batch_idx = offset // width
    w_idx = offset % width
    in_offset = (batch_idx * width + w_idx)
    in_val = tl.load(in_ptr + in_offset)
    out_val = tl.sum(in_val, axis=0)
    tl.store(out_ptr + in_offset, out_val)

# Triton kernel for GELU activation
@triton.jit
def gelu_kernel(
    in_ptr, out_ptr,
    batch_size, height, width,
    out_channels,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    batch_idx = offset // (height * width)
    h_idx = (offset // width) % height
    w_idx = offset % width
    in_offset = (batch_idx * height * width + h_idx * width + w_idx)
    in_val = tl.load(in_ptr + in_offset)
    out_val = 0.5 * in_val * (1 + tl.erf(in_val / torch.sqrt(2)))
    tl.store(out_ptr + in_offset, out_val)

# Triton kernel for bias addition
@triton.jit
def bias_add_kernel(
    in_ptr, bias_ptr, out_ptr,
    batch_size, height, width,
    out_channels,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    batch_idx = offset // (height * width)
    h_idx = (offset // width) % height
    w_idx = offset % width
    in_offset = (batch_idx * height * width + h_idx * width + w_idx)
    bias_offset = offset % out_channels
    in_val = tl.load(in_ptr + in_offset)
    bias_val = tl.load(bias_ptr + bias_offset)
    out_val = in_val + bias_val
    tl.store(out_ptr + in_offset, out_val)

# Custom CUDA C++ extension for ConvTranspose2d
cpp_sources = """
#include <cuda_runtime.h>
#include <math_constants.h>

__global__ void conv_transpose_kernel(
    const float* in, float* out,
    int in_channels, int out_channels, int kernel_size, int stride, int padding, int output_padding,
    int batch_size, int height, int width
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int out_c = pid % out_channels;
    int out_h = (pid / out_channels) % height;
    int out_w = (pid / (out_channels * height)) % width;
    int batch_idx = pid / (out_channels * height * width);

    int in_h = (out_h * stride) - output_padding;
    int in_w = out_w * stride;
    int in_c = out_c;

    float val = 0.0f;
    for (int i = -padding; i <= padding; ++i) {
        for (int j = -padding; j <= padding; ++j) {
            int in_h_idx = in_h + i;
            int in_w_idx = in_w + j;
            if (in_h_idx >= 0 && in_h_idx < height && in_w_idx >= 0 && in_w_idx < width) {
                int in_offset = in_c * height * width + in_h_idx * width + in_w_idx;
                val += in[in_offset];
            }
        }
    }

    int out_offset = out_c * batch_size * height * width + out_h * width * batch_size + out_w * batch_size + batch_idx;
    out[out_offset] = val;
}
"""

# Load the CUDA C++ extension
conv_transpose_cuda = load_inline(
    name="conv_transpose_cuda",
    cpp_sources=cpp_sources,
    functions=["conv_transpose_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.bias_shape = bias_shape
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        # ConvTranspose2d
        batch_size, in_channels, height, width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding
        output_padding = self.output_padding

        # Allocate output
        out = torch.empty_like(x)

        # Launch ConvTranspose2d kernel
        grid = (out_channels * height * width + 127) // 128
        conv_transpose_cuda.conv_transpose_kernel(
            in=x, out=out,
            in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size,
            stride=stride, padding=padding, output_padding=output_padding,
            batch_size=batch_size, height=height, width=width,
            grid=grid, block=(128, 1, 1)
        )

        # Min operation along channel dimension
        out_min = torch.empty(batch_size, 1, height, width, device=x.device, dtype=x.dtype)
        grid = (height * width + 127) // 128
        min_channel_kernel[(grid,)](
            in_ptr=out.data_ptr(), out_ptr=out_min.data_ptr(),
            batch_size=batch_size, height=height, width=width,
            out_channels=out_channels,
            num_warps=4
        )

        # Sum operation along height dimension
        out_sum = torch.empty(batch_size, 1, width, device=x.device, dtype=x.dtype)
        grid = (width + 127) // 128
        sum_height_kernel[(grid,)](
            in_ptr=out_min.data_ptr(), out_ptr=out_sum.data_ptr(),
            batch_size=batch_size, width=width, out_channels=1,
            num_warps=4
        )

        # GELU activation
        out_gelu = torch.empty_like(out_sum)
        grid = (width + 127) // 128
        gelu_kernel[(grid,)](
            in_ptr=out_sum.data_ptr(), out_ptr=out_gelu.data_ptr(),
            batch_size=batch_size, height=1, width=width,
            out_channels=1,
            num_warps=4
        )

        # Bias addition
        out_final = torch.empty_like(out_gelu)
        grid = (width + 127) // 128
        bias_add_kernel[(grid,)](
            in_ptr=out_gelu.data_ptr(), bias_ptr=self.bias.data_ptr(),
            out_ptr=out_final.data_ptr(),
            batch_size=batch_size, height=1, width=width,
            out_channels=1,
            num_warps=4
        )

        return out_final