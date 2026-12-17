import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 2D transposed convolution
@triton.jit
def conv_transpose2d_kernel(
    in_channels,
    out_channels,
    kernel_h,
    kernel_w,
    stride_h,
    stride_w,
    padding_h,
    padding_w,
    input_ptr,
    output_ptr,
    bias_ptr,
    batch_size,
    height,
    width,
    out_height,
    out_width,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    dtype: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    o = tl.load(output_ptr + offset, mask=offset < out_width * out_height * out_channels, other=0.0)
    if bias_ptr is not None:
        o += tl.load(bias_ptr + pid, mask=pid < out_channels, other=0.0)
    tl.store(output_ptr + offset, o, mask=offset < out_width * out_height * out_channels)

# Custom CUDA C++ kernel for 2D transposed convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

__global__ void conv_transpose2d_kernel(
    int in_channels,
    int out_channels,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    const half* input,
    half* output,
    const half* bias,
    int batch_size,
    int height,
    int width,
    int out_height,
    int out_width
) {
    int batch = blockIdx.x;
    int out_y = blockIdx.y;
    int out_x = blockIdx.z;
    int out_idx = out_y * out_width + out_x;
    int out_channel = threadIdx.x;
    int in_channel = threadIdx.y;
    int kernel_y = threadIdx.z;
    int kernel_x = threadIdx.w;

    int in_y = out_y * stride_h - padding_h + kernel_y;
    int in_x = out_x * stride_w - padding_w + kernel_x;

    float sum = 0.0f;
    for (int b = 0; b < batch_size; ++b) {
        for (int c = 0; c < in_channels; ++c) {
            for (int y = 0; y < height; ++y) {
                for (int x = 0; x < width; ++x) {
                    int in_idx = b * in_channels * height * width + c * height * width + y * width + x;
                    int out_idx = b * out_channels * out_height * out_width + out_channel * out_height * out_width + out_y * out_width + out_x;
                    if (in_y >= 0 && in_y < height && in_x >= 0 && in_x < width) {
                        sum += __half2float(input[in_idx]);
                    }
                }
            }
        }
    }
    if (bias != nullptr) {
        sum += __half2float(bias[out_channel]);
    }
    output[out_idx] = __float2half(sum);
}
"""

def load_custom_kernel():
    return load_inline(
        name="conv_transpose2d",
        cpp_sources=cpp_sources,
        cuda_sources="",
        functions=["conv_transpose2d_kernel"],
        verbose=False
    )

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), bias: bool = False):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_h, self.kernel_w = kernel_size
        self.stride_h, self.stride_w = stride
        self.padding_h, self.padding_w = padding
        self.bias = bias
        self.custom_kernel = load_custom_kernel()
        self.register_buffer("bias", torch.zeros(out_channels, dtype=torch.bfloat16) if bias else None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, in_channels, height, width = x.shape
        out_channels = self.out_channels
        kernel_h, kernel_w = self.kernel_h, self.kernel_w
        stride_h, stride_w = self.stride_h, self.stride_w
        padding_h, padding_w = self.padding_h, self.padding_w

        # Compute output dimensions
        out_height = (height - 1) * stride_h + kernel_h - 2 * padding_h
        out_width = (width - 1) * stride_w + kernel_w - 2 * padding_w

        # Allocate output
        output = torch.empty((batch_size, out_channels, out_height, out_width), dtype=x.dtype, device=x.device)

        # Launch kernel
        grid = (batch_size, out_height, out_width)
        block = (out_channels, in_channels, kernel_h, kernel_w)
        self.custom_kernel(
            torch.tensor(self.in_channels, device=x.device),
            torch.tensor(self.out_channels, device=x.device),
            torch.tensor(self.kernel_h, device=x.device),
            torch.tensor(self.kernel_w, device=x.device),
            torch.tensor(self.stride_h, device=x.device),
            torch.tensor(self.stride_w, device=x.device),
            torch.tensor(self.padding_h, device=x.device),
            torch.tensor(self.padding_w, device=x.device),
            x,
            output,
            self.bias if self.bias else None,
            torch.tensor(batch_size, device=x.device),
            torch.tensor(height, device=x.device),
            torch.tensor(width, device=x.device),
            torch.tensor(out_height, device=x.device),
            torch.tensor(out_width, device=x.device),
            grid=grid,
            block=block
        )

        return output