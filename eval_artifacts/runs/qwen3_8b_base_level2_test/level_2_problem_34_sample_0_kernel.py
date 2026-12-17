import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 3D transposed convolution
@triton.jit
def conv_transpose3d_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, kernel_size, stride, padding,
    batch_size, D, H, W,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr
):
    # Compute the 3D index
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < (out_channels * D * H * W)

    # Compute the input indices
    input_indices = offset // (D * H * W) * (in_channels * D * H * W) + offset % (D * H * W)
    input_indices = input_indices + tl.arange(0, GROUP_SIZE) * (in_channels * D * H * W)

    # Load input values
    input_vals = tl.load(input_ptr + input_indices, mask=mask, other=0.0)

    # Compute the output indices
    output_indices = offset + tl.arange(0, GROUP_SIZE) * (out_channels * D * H * W)

    # Compute the transposed convolution
    for i in range(kernel_size):
        for j in range(kernel_size):
            for k in range(kernel_size):
                input_offset = input_indices + (i * D + j) * H * W + k
                output_offset = output_indices + i * D * H * W + j * H * W + k
                output_vals = tl.load(output_ptr + output_offset, mask=mask, other=0.0)
                output_vals += input_vals * (1.0 / (kernel_size ** 3))
                tl.store(output_ptr + output_offset, output_vals, mask=mask)

# Triton kernel for layer normalization
@triton.jit
def layer_norm_kernel(
    input_ptr, output_ptr,
    in_channels, eps,
    batch_size, D, H, W,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < (D * H * W)

    # Compute mean and variance
    mean = tl.sum(tl.load(input_ptr + offset, mask=mask, other=0.0)) / (D * H * W)
    var = tl.sum((tl.load(input_ptr + offset, mask=mask, other=0.0) - mean) ** 2) / (D * H * W)

    # Normalize
    for i in range(batch_size):
        for j in range(in_channels):
            for k in range(D * H * W):
                x = tl.load(input_ptr + i * in_channels * D * H * W + j * D * H * W + k, mask=mask, other=0.0)
                x = (x - mean) / tl.sqrt(var + eps)
                tl.store(output_ptr + i * in_channels * D * H * W + j * D * H * W + k, x, mask=mask)

# Triton kernel for GELU activation
@triton.jit
def gelu_kernel(
    input_ptr, output_ptr,
    in_channels, batch_size, D, H, W,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < (batch_size * in_channels * D * H * W)

    for i in range(batch_size):
        for j in range(in_channels):
            for k in range(D * H * W):
                x = tl.load(input_ptr + i * in_channels * D * H * W + j * D * H * W + k, mask=mask, other=0.0)
                x = x * (1.0 + tl.erf(x / tl.sqrt(2.0)))
                tl.store(output_ptr + i * in_channels * D * H * W + j * D * H * W + k, x, mask=mask)

# Triton kernel for scaling
@triton.jit
def scale_kernel(
    input_ptr, output_ptr,
    in_channels, batch_size, D, H, W,
    scaling_factor,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < (batch_size * in_channels * D * H * W)

    for i in range(batch_size):
        for j in range(in_channels):
            for k in range(D * H * W):
                x = tl.load(input_ptr + i * in_channels * D * H * W + j * D * H * W + k, mask=mask, other=0.0)
                x *= scaling_factor
                tl.store(output_ptr + i * in_channels * D * H * W + j * D * H * W + k, x, mask=mask)

# Custom CUDA C++ extension for 3D transposed convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <math_constants.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    float* output,
    int in_channels, int out_channels, int kernel_size, int stride, int padding,
    int batch_size, int D, int H, int W
) {
    int batch_idx = blockIdx.x;
    int out_channel_idx = threadIdx.x;
    int out_idx = out_channel_idx + blockIdx.y * blockDim.x;
    int out_offset = out_idx * D * H * W;
    int in_offset = batch_idx * in_channels * D * H * W;

    for (int d = 0; d < D; ++d) {
        for (int h = 0; h < H; ++h) {
            for (int w = 0; w < W; ++w) {
                float val = 0.0f;
                for (int kd = 0; kd < kernel_size; ++kd) {
                    for (int kh = 0; kh < kernel_size; ++kh) {
                        for (int kw = 0; kw < kernel_size; ++kw) {
                            int in_d = d - kd;
                            int in_h = h - kh;
                            int in_w = w - kw;
                            if (in_d >= 0 && in_d < D && in_h >= 0 && in_h < H && in_w >= 0 && in_w < W) {
                                int in_idx = in_offset + in_d * H * W + in_h * W + in_w;
                                val += input[in_idx];
                            }
                        }
                    }
                }
                output[out_offset + d * H * W + h * W + w] = val / (kernel_size * kernel_size * kernel_size);
            }
        }
    }
}
"""

# Load the CUDA C++ extension
cpp_extension = load_inline(
    name="conv_transpose3d",
    cpp_sources=cpp_sources,
    functions=["conv_transpose3d_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias=True, eps=1e-5, scaling_factor=1.0):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.bias = bias
        self.eps = eps
        self.scaling_factor = scaling_factor

    def forward(self, x):
        # 3D Transposed Convolution
        batch_size, in_channels, D, H, W = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding

        # Allocate output
        output = torch.empty((batch_size, out_channels, D * stride, H * stride, W * stride), dtype=x.dtype, device=x.device)

        # Launch 3D transposed convolution kernel
        grid = (out_channels, 1)
        cpp_extension.conv_transpose3d_kernel(
            input=x,
            output=output,
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            batch_size=batch_size,
            D=D,
            H=H,
            W=W,
            grid=grid
        )

        # Layer Normalization
        output = output.view(batch_size * out_channels, D * stride, H * stride, W * stride)
        output = output.contiguous()
        output = output.view(batch_size, out_channels, D * stride, H * stride, W * stride)

        # Layer normalization
        mean = output.mean(dim=(2, 3, 4), keepdim=True)
        var = output.var(dim=(2, 3, 4), keepdim=True, unbiased=False)
        output = (output - mean) / torch.sqrt(var + self.eps)

        # GELU activation
        output = output * (1.0 + torch.erf(output / torch.sqrt(2.0)))

        # Scaling
        output *= self.scaling_factor

        return output