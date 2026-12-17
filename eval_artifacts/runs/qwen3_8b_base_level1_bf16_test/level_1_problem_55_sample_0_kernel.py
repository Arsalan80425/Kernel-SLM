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
    off_b = pid * BLOCK_SIZE
    off_b = tl.arange(0, BLOCK_SIZE) + off_b
    off_b = tl.where(off_b >= batch_size, 0, off_b)

    # Compute the position in the input
    off_h = tl.arange(0, BLOCK_SIZE)
    off_w = tl.arange(0, BLOCK_SIZE)
    off_c = tl.arange(0, out_channels)
    off_k = tl.arange(0, kernel_size)

    # Compute the output indices
    h = off_h + padding
    w = off_w + padding
    h_out = h // stride
    w_out = w // stride
    h_out = tl.where(h_out >= height, 0, h_out)
    w_out = tl.where(w_out >= width, 0, w_out)

    # Compute the input indices
    h_in = h - (h % stride)
    w_in = w - (w % stride)
    h_in = tl.where(h_in < 0, 0, h_in)
    w_in = tl.where(w_in < 0, 0, w_in)

    # Load input values
    input_vals = tl.load(
        input_ptr + off_b[:, None, None, None] * in_channels * height * width +
        off_c[None, :, None, None] * height * width +
        off_h[None, None, :, None] * width +
        off_w[None, None, None, :], 
        mask=off_b < batch_size,
        other=0.0
    )

    # Compute the convolution
    output_vals = tl.sum(
        input_vals * tl.ones((kernel_size, kernel_size), dtype=tl.float32),
        axis=(1, 2)
    )

    # Store output values
    tl.store(
        output_ptr + off_b[:, None, None, None] * out_channels * height * width +
        off_c[None, :, None, None] * height * width +
        off_h[None, None, :, None] * width +
        off_w[None, None, None, :], 
        output_vals,
        mask=off_b < batch_size
    )

# Triton kernel launcher
def conv2d_launcher(input, output, in_channels, out_channels, kernel_size, stride, padding, dilation):
    batch_size, in_c, h, w = input.shape
    out_h = (h + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
    out_w = (w + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
    num_blocks = (batch_size + BLOCK_SIZE - 1) // BLOCK_SIZE
    conv2d_kernel[(num_blocks,)](
        input, output,
        in_channels, out_channels, kernel_size,
        stride, padding, dilation,
        batch_size, h, w,
        BLOCK_SIZE
    )

# Custom CUDA C++ kernel for 2D convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void conv2d_kernel(
    const half* input, half* output,
    int in_channels, int out_channels, int kernel_size,
    int stride, int padding, int dilation,
    int batch_size, int height, int width
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int off_b = pid * blockDim.x;
    int off_b = pid;
    int off_h = threadIdx.y;
    int off_w = threadIdx.z;
    int off_c = threadIdx.w;
    int off_k = threadIdx.x;

    int h = off_h + padding;
    int w = off_w + padding;
    int h_out = h / stride;
    int w_out = w / stride;
    h_out = (h_out >= height) ? 0 : h_out;
    w_out = (w_out >= width) ? 0 : w_out;

    int h_in = h - (h % stride);
    int w_in = w - (w % stride);
    h_in = (h_in < 0) ? 0 : h_in;
    w_in = (w_in < 0) ? 0 : w_in;

    float sum = 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
        for (int c = 0; c < in_channels; ++c) {
            for (int h_in = 0; h_in < height; ++h_in) {
                for (int w_in = 0; w_in < width; ++w_in) {
                    int idx = (off_b * in_channels * height * width) +
                              (c * height * width) +
                              (h_in * width) +
                              w_in;
                    sum += __half2float(input[idx]);
                }
            }
        }
    }

    int idx = (off_b * out_channels * height * width) +
              (off_c * height * width) +
              (h_out * width) +
              w_out;
    output[idx] = __float2half(sum);
}
"""

# Load the CUDA C++ kernel
conv2d_kernel_cuda = load_inline(
    name="conv2d_kernel",
    cpp_sources=cpp_sources,
    cuda_sources="",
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
        batch_size, in_c, h, w = x.shape
        out_h = (h + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1
        out_w = (w + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1
        output = torch.empty((batch_size, self.out_channels, out_h, out_w), dtype=x.dtype, device=x.device)

        if x.dtype == torch.bfloat16:
            # Use Triton kernel for BF16
            conv2d_launcher(x, output, self.in_channels, self.out_channels, self.kernel_size, self.stride, self.padding, self.dilation)
        else:
            # Use CUDA C++ kernel for FP32
            conv2d_kernel_cuda(
                input=x.contiguous().view(-1),
                output=output.view(-1),
                in_channels=self.in_channels,
                out_channels=self.out_channels,
                kernel_size=self.kernel_size,
                stride=self.stride,
                padding=self.padding,
                dilation=self.dilation,
                batch_size=batch_size,
                height=h,
                width=w
            )

        return output