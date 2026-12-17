import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 3D convolution
triton_kernel_code = """
#include <cuda_runtime.h>
#include <math_constants.h>

template <typename scalar_t>
__global__ void conv3d_kernel(
    const scalar_t* input,
    const scalar_t* weight,
    scalar_t* output,
    int64_t batch_size,
    int64_t in_channels,
    int64_t out_channels,
    int64_t kernel_d,
    int64_t kernel_h,
    int64_t kernel_w,
    int64_t stride_d,
    int64_t stride_h,
    int64_t stride_w,
    int64_t padding_d,
    int64_t padding_h,
    int64_t padding_w,
    int64_t dilation_d,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t out_depth,
    int64_t out_height,
    int64_t out_width
) {
    int64_t batch_idx = blockIdx.z;
    int64_t out_depth_idx = blockIdx.y;
    int64_t out_height_idx = blockIdx.x;
    int64_t out_width_idx = threadIdx.z;
    int64_t out_depth_idx_in_block = threadIdx.y;
    int64_t out_height_idx_in_block = threadIdx.x;
    int64_t out_width_idx_in_block = threadIdx.z;

    int64_t in_depth_start = out_depth_idx * stride_d - padding_d;
    int64_t in_height_start = out_height_idx * stride_h - padding_h;
    int64_t in_width_start = out_width_idx * stride_w - padding_w;

    int64_t in_depth_end = in_depth_start + kernel_d * dilation_d - 1;
    int64_t in_height_end = in_height_start + kernel_h * dilation_h - 1;
    int64_t in_width_end = in_width_start + kernel_w * dilation_w - 1;

    int64_t in_depth_idx = in_depth_start;
    int64_t in_height_idx = in_height_start;
    int64_t in_width_idx = in_width_start;

    scalar_t acc = 0;

    for (int64_t kd = 0; kd < kernel_d; kd++) {
        for (int64_t kh = 0; kh < kernel_h; kh++) {
            for (int64_t kw = 0; kw < kernel_w; kw++) {
                int64_t in_depth = in_depth_idx + kd * dilation_d;
                int64_t in_height = in_height_idx + kh * dilation_h;
                int64_t in_width = in_width_idx + kw * dilation_w;

                int64_t in_channel_idx = threadIdx.z;
                int64_t weight_idx = (kd * kernel_h * kernel_w + kh * kernel_w + kw) * in_channels + in_channel_idx;
                int64_t input_idx = batch_idx * in_channels * depth * height * width + in_channel_idx * depth * height * width + in_depth * height * width + in_height * width + in_width;
                int64_t weight_idx = (kd * kernel_h * kernel_w + kh * kernel_w + kw) * in_channels + in_channel_idx;
                int64_t output_idx = batch_idx * out_channels * out_depth * out_height * out_width + out_depth_idx * out_height * out_width * out_channels + out_height_idx * out_width * out_channels + out_width_idx * out_channels + out_depth_idx_in_block * out_height * out_width * out_channels + out_height_idx_in_block * out_width * out_channels + out_width_idx_in_block * out_channels + threadIdx.z;

                acc += input[input_idx] * weight[weight_idx];
            }
        }
    }

    output[output_idx] = acc;
}
"""

# Load the Triton kernel
conv3d_kernel = load_inline(
    name="conv3d_kernel",
    cpp_sources=[],
    cuda_sources=[triton_kernel_code],
    functions=["conv3d_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), dilation: tuple = (1, 1, 1), groups: int = 1, bias: bool = False):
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
        batch_size, in_channels, depth, height, width = x.shape
        kernel_d, kernel_h, kernel_w = self.kernel_size
        stride_d, stride_h, stride_w = self.stride
        padding_d, padding_h, padding_w = self.padding
        dilation_d, dilation_h, dilation_w = self.dilation

        # Compute output dimensions
        out_depth = (depth + 2 * padding_d - dilation_d * (kernel_d - 1) - 1) // stride_d + 1
        out_height = (height + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) // stride_h + 1
        out_width = (width + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) // stride_w + 1

        # Initialize output
        output = torch.empty(
            (batch_size, self.out_channels, out_depth, out_height, out_width),
            dtype=x.dtype,
            device=x.device
        )

        # Launch kernel
        grid = (out_depth, out_height, batch_size)
        block = (kernel_w, kernel_h, kernel_d)
        conv3d_kernel[grid, block, 0](
            x,
            torch.randn(self.out_channels, self.in_channels, *self.kernel_size, device=x.device, dtype=x.dtype),
            output,
            batch_size,
            self.in_channels,
            self.out_channels,
            kernel_d,
            kernel_h,
            kernel_w,
            stride_d,
            stride_h,
            stride_w,
            padding_d,
            padding_h,
            padding_w,
            dilation_d,
            dilation_h,
            dilation_w,
            out_depth,
            out_height,
            out_width
        )

        return output