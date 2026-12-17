import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for convolution
@triton.jit
def conv_kernel(
    in_ptr, out_ptr, bias_ptr,
    in_channels, out_channels, kernel_size,
    height, width,
    stride, padding,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off_out = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    out_h = (off_out // (width * out_channels)) % height
    out_w = (off_out // out_channels) % width
    out_c = off_out % out_channels

    # Compute the corresponding input positions
    in_h = out_h * stride - padding
    in_w = out_w * stride - padding
    in_c = out_c

    # Initialize accumulator
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    # Iterate over input channels
    for in_c in range(in_channels):
        # Load input data
        in_offset = (in_c * height * width) + (in_h * width + in_w)
        in_val = tl.load(in_ptr + in_offset, mask=tl.arange(0, BLOCK_SIZE) < height * width, other=0.0)
        # Multiply by bias
        bias_val = tl.load(bias_ptr + in_c, mask=tl.arange(0, BLOCK_SIZE) < out_channels, other=0.0)
        in_val = in_val * bias_val
        # Accumulate
        acc += in_val

    # Apply tanh and scaling
    acc = tl.tanh(acc)
    acc = acc * scaling_factor

    # Store output
    tl.store(out_ptr + off_out, acc)

# Triton kernel for max pooling
@triton.jit
def max_pool_kernel(
    in_ptr, out_ptr,
    in_channels, out_channels, height, width,
    pool_kernel_size,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off_out = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    out_h = (off_out // (width * out_channels)) % height
    out_w = (off_out // out_channels) % width
    out_c = off_out % out_channels

    # Compute the corresponding input positions
    in_h_start = out_h * pool_kernel_size
    in_w_start = out_w * pool_kernel_size

    # Initialize max value
    max_val = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    # Iterate over the pooling window
    for i in range(pool_kernel_size):
        for j in range(pool_kernel_size):
            in_offset = (out_c * height * width) + (in_h_start + i) * width + (in_w_start + j)
            val = tl.load(in_ptr + in_offset, mask=tl.arange(0, BLOCK_SIZE) < height * width, other=-float('inf'))
            max_val = tl.maximum(max_val, val)

    # Store output
    tl.store(out_ptr + off_out, max_val)

# Custom CUDA C++ kernel for convolution and max pooling
cpp_sources = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__global__ void conv_kernel(
    const half* in, half* out, const half* bias,
    int in_channels, int out_channels, int kernel_size,
    int height, int width,
    int stride, int padding,
    int block_size
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= block_size) return;

    int out_c = idx % out_channels;
    int out_w = (idx / out_channels) % width;
    int out_h = (idx / (out_channels * width)) % height;

    int in_h = out_h * stride - padding;
    int in_w = out_w * stride - padding;

    float acc = 0.0f;
    for (int in_c = 0; in_c < in_channels; ++in_c) {
        int in_offset = in_c * height * width + in_h * width + in_w;
        float in_val = __half2float(in[in_offset]);
        float bias_val = __half2float(bias[out_c]);
        acc += in_val * bias_val;
    }

    acc = tanhf(acc) * scaling_factor;
    out[idx] = __float2half(acc);
}

__global__ void max_pool_kernel(
    const half* in, half* out,
    int in_channels, int out_channels, int height, int width,
    int pool_kernel_size,
    int block_size
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= block_size) return;

    int out_c = idx % out_channels;
    int out_w = (idx / out_channels) % width;
    int out_h = (idx / (out_channels * width)) % height;

    float max_val = -INFINITY;
    for (int i = 0; i < pool_kernel_size; ++i) {
        for (int j = 0; j < pool_kernel_size; ++j) {
            int in_offset = out_c * height * width + (out_h * pool_kernel_size + i) * width + (out_w * pool_kernel_size + j);
            float val = __half2float(in[in_offset]);
            max_val = fmaxf(max_val, val);
        }
    }

    out[idx] = __float2half(max_val);
}
"""

# Load the CUDA C++ kernel
class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor, bias_shape, pool_kernel_size):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.scaling_factor = scaling_factor
        self.bias_shape = bias_shape
        self.pool_kernel_size = pool_kernel_size

        # Register the CUDA C++ kernel
        self.conv_kernel = load_inline(
            name="conv_kernel",
            cpp_sources=cpp_sources,
            cuda_sources="",
            functions=["conv_kernel", "max_pool_kernel"],
            verbose=False
        )

    def forward(self, x):
        # Ensure input is in BF16
        x = x.to(torch.bfloat16)

        # Allocate output
        batch_size, in_channels, height, width = x.shape
        out_channels = self.out_channels
        out_height = (height + 2 * self.padding - self.kernel_size) // self.stride + 1
        out_width = (width + 2 * self.padding - self.kernel_size) // self.stride + 1
        out_shape = (batch_size, out_channels, out_height, out_width)

        # Convolution
        out = torch.empty(out_shape, dtype=torch.bfloat16, device=x.device)
        self.conv_kernel(
            in=x.contiguous().view(-1),
            out=out.contiguous().view(-1),
            bias=self.bias,
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_size=self.kernel_size,
            height=height,
            width=width,
            stride=self.stride,
            padding=self.padding,
            block_size=out_shape[1] * out_shape[2] * out_shape[3]
        )

        # Max pooling
        out = out.view(out_shape)
        out = out.contiguous().view(-1)
        self.max_pool_kernel(
            in=out,
            out=out,
            in_channels=self.out_channels,
            out_channels=self.out_channels,
            height=out_shape[2],
            width=out_shape[3],
            pool_kernel_size=self.pool_kernel_size,
            block_size=out_shape[0] * out_shape[1] * out_shape[2] * out_shape[3]
        )

        # Reshape and return
        return out.view(out_shape)