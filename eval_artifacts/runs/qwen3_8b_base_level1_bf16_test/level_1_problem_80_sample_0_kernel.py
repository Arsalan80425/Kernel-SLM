import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 2D convolution
@triton.jit
def conv2d_kernel(
    input_ptr, weight_ptr, output_ptr,
    input_shape, weight_shape, output_shape,
    stride_h, stride_w,
    padding_h, padding_w,
    dilation_h, dilation_w,
    batch_size, in_channels, out_channels, kernel_h, kernel_w,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    num_warps: tl.constexpr,
    num_stages: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE
    # Compute the output position
    oh = offset // (out_channels * out_channels)
    ow = (offset % (out_channels * out_channels)) // out_channels
    oc = offset % out_channels
    # Compute the input position
    ih = oh * stride_h - padding_h
    iw = ow * stride_w - padding_w
    # Compute the input indices
    for kh in range(kernel_h):
        for kw in range(kernel_w):
            # Compute the input position with dilation
            ih_d = ih + kh * dilation_h
            iw_d = iw + kw * dilation_w
            # Compute the input index
            idx = (batch_size * in_channels * (ih_d * out_channels + oc) + oc * out_channels + oc) + (iw_d * out_channels + oc)
            # Load input value
            input_val = tl.load(input_ptr + idx, mask=idx < input_shape)
            # Accumulate
            output_val = tl.load(output_ptr + idx, mask=idx < output_shape)
            output_val += input_val * weight_ptr[kh * kernel_w + kw]
            tl.store(output_ptr + idx, output_val, mask=idx < output_shape)

# Custom CUDA C++ kernel for 2D convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <stdio.h>

__global__ void conv2d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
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
    int height,
    int width,
    int out_h,
    int out_w
) {
    int batch = blockIdx.x;
    int oc = blockIdx.y;
    int oh = threadIdx.x;
    int ow = threadIdx.y;

    int ih = oh * stride_h - padding_h;
    int iw = ow * stride_w - padding_w;

    float val = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        for (int kw = 0; kw < kernel_w; ++kw) {
            int ih_d = ih + kh * dilation_h;
            int iw_d = iw + kw * dilation_w;
            int idx = batch * in_channels * height * width + (oc * in_channels + oc) * height * width + (ih_d * width + iw_d) * in_channels + oc;
            val += input[idx] * weight[kh * kernel_w + kw];
        }
    }
    output[batch * out_channels * out_h * out_w + oc * out_h * out_w + oh * out_w + ow] = val;
}
"""

# Load the CUDA C++ kernel
conv2d_cuda = load_inline(
    name="conv2d_cuda",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["conv2d_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: tuple = (0, 0), dilation: tuple = (1, 1), bias: bool = False):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.bias = bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, in_channels, height, width = x.shape
        kernel_h, kernel_w = self.kernel_size
        stride_h, stride_w = self.stride, self.stride
        padding_h, padding_w = self.padding
        dilation_h, dilation_w = self.dilation

        # Compute output dimensions
        out_h = (height + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) // stride_h + 1
        out_w = (width + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) // stride_w + 1

        # Allocate output tensor
        output = torch.empty((batch_size, self.out_channels, out_h, out_w), dtype=x.dtype, device=x.device)

        # Launch Triton kernel
        grid = (self.out_channels * out_h * out_w,)
        conv2d_kernel[grid](
            x.data_ptr(), None, output.data_ptr(),
            torch.tensor([batch_size, in_channels, height, width], device=x.device),
            torch.tensor([self.out_channels, kernel_h, kernel_w], device=x.device),
            torch.tensor([batch_size, self.out_channels, out_h, out_w], device=x.device),
            self.stride, self.stride,
            self.padding[0], self.padding[1],
            self.dilation[0], self.dilation[1],
            batch_size, in_channels, self.out_channels, kernel_h, kernel_w,
            128, 1, 4, 2
        )

        return output