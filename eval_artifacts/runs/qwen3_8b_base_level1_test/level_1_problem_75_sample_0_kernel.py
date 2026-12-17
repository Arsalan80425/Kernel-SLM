import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 2D transposed convolution
@triton.jit
def conv_transpose2d_kernel(
    in_channels: tl.int32,
    out_channels: tl.int32,
    kernel_h: tl.int32,
    kernel_w: tl.int32,
    stride_h: tl.int32,
    stride_w: tl.int32,
    padding_h: tl.int32,
    padding_w: tl.int32,
    dilation_h: tl.int32,
    dilation_w: tl.int32,
    groups: tl.int32,
    input_ptr: tl.ptr,
    weight_ptr: tl.ptr,
    bias_ptr: tl.ptr,
    output_ptr: tl.ptr,
    input_batch: tl.int32,
    input_channels: tl.int32,
    input_height: tl.int32,
    input_width: tl.int32,
    output_height: tl.int32,
    output_width: tl.int32,
    output_channels: tl.int32,
    BLOCK_SIZE: tl.constexpr,
):
    # Compute output indices
    pid = tl.program_id(0)
    o = pid
    o_h = o // (output_width * output_channels)
    o_w = (o // output_channels) % output_width
    o_c = o % output_channels

    # Compute input indices
    i_h = o_h * stride_h - padding_h
    i_w = o_w * stride_w - padding_w
    for k in range(kernel_h):
        for l in range(kernel_w):
            i_h += dilation_h * k
            i_w += dilation_w * l
            if i_h >= 0 and i_h < input_height and i_w >= 0 and i_w < input_width:
                for g in range(groups):
                    c = g * (input_channels // groups) + o_c % (input_channels // groups)
                    input_idx = (o_batch * input_channels + c * input_height * input_width + i_h * input_width + i_w)
                    weight_idx = (o_c * input_channels // groups + g) * kernel_h * kernel_w + k * kernel_w + l
                    val = tl.load(input_ptr + input_idx)
                    val = val * tl.load(weight_ptr + weight_idx)
                    tl.atomic_add(output_ptr + o * output_channels + o_c, val)

    # Add bias if present
    if bias_ptr is not None:
        bias_val = tl.load(bias_ptr + o_c)
        tl.atomic_add(output_ptr + o * output_channels + o_c, bias_val)

# Triton kernel launcher
def conv_transpose2d_launcher(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    output: torch.Tensor,
    in_channels: int,
    out_channels: int,
    kernel_h: int,
    kernel_w: int,
    stride_h: int,
    stride_w: int,
    padding_h: int,
    padding_w: int,
    dilation_h: int,
    dilation_w: int,
    groups: int,
):
    # Compute output shape
    output_height = (input.shape[2] - 1) * stride_h + kernel_h - 2 * padding_h
    output_width = (input.shape[3] - 1) * stride_w + kernel_w - 2 * padding_w

    # Launch kernel
    num_elements = output_height * output_width * out_channels
    grid = (num_elements + 1023) // 1024
    conv_transpose2d_kernel[grid, 1, 1](
        in_channels,
        out_channels,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        dilation_h,
        dilation_w,
        groups,
        input,
        weight,
        bias,
        output,
        input.shape[0],
        in_channels,
        input.shape[2],
        input.shape[3],
        output_height,
        output_width,
        out_channels,
        1024
    )

# Custom CUDA C++ kernel for 2D transposed convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <stdio.h>

__global__ void conv_transpose2d_kernel(
    int in_channels,
    int out_channels,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w,
    int groups,
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int input_batch,
    int input_channels,
    int input_height,
    int input_width,
    int output_height,
    int output_width,
    int output_channels
) {
    int o = threadIdx.x + blockIdx.x * blockDim.x;
    if (o >= output_height * output_width * output_channels) return;

    int o_h = o / (output_width * output_channels);
    int o_w = (o / output_channels) % output_width;
    int o_c = o % output_channels;

    int i_h = o_h * stride_h - padding_h;
    int i_w = o_w * stride_w - padding_w;

    for (int k = 0; k < kernel_h; ++k) {
        for (int l = 0; l < kernel_w; ++l) {
            i_h += dilation_h * k;
            i_w += dilation_w * l;
            if (i_h >= 0 && i_h < input_height && i_w >= 0 && i_w < input_width) {
                for (int g = 0; g < groups; ++g) {
                    int c = g * (input_channels / groups) + o_c % (input_channels / groups);
                    int input_idx = (o_batch * input_channels + c * input_height * input_width + i_h * input_width + i_w);
                    int weight_idx = (o_c * (input_channels / groups) + g) * kernel_h * kernel_w + k * kernel_w + l;
                    float val = input[input_idx];
                    val *= weight[weight_idx];
                    atomicAdd(&output[o * output_channels + o_c], val);
                }
            }
        }
    }

    if (bias != nullptr) {
        float bias_val = bias[o_c];
        atomicAdd(&output[o * output_channels + o_c], bias_val);
    }
}
"""

# Load inline CUDA C++ kernel
conv_transpose2d_cuda = load_inline(
    name="conv_transpose2d_cuda",
    cpp_sources=cpp_sources,
    functions=["conv_transpose2d_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), dilation: tuple = (1, 1), groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.bias = bias

        # Initialize weights and bias
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels // groups, *kernel_size))
        if bias:
            self.bias = nn.Parameter(torch.randn(out_channels))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute output shape
        kernel_h, kernel_w = self.kernel_size
        stride_h, stride_w = self.stride
        padding_h, padding_w = self.padding
        dilation_h, dilation_w = self.dilation
        groups = self.groups
        in_channels = self.in_channels
        out_channels = self.out_channels

        output_height = (x.shape[2] - 1) * stride_h + kernel_h - 2 * padding_h
        output_width = (x.shape[3] - 1) * stride_w + kernel_w - 2 * padding_w

        # Initialize output
        output = torch.zeros((x.shape[0], out_channels, output_height, output_width), dtype=x.dtype, device=x.device)

        # Launch Triton kernel
        conv_transpose2d_launcher(
            x,
            self.weight,
            self.bias,
            output,
            in_channels,
            out_channels,
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            padding_h,
            padding_w,
            dilation_h,
            dilation_w,
            groups
        )

        return output