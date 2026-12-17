import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 2D transposed convolution
@triton.jit
def conv_transpose2d_kernel(
    input_ptr, output_ptr, weight_ptr, bias_ptr,
    in_channels, out_channels, kernel_h, kernel_w,
    stride_h, stride_w, padding_h, padding_w,
    dilation_h, dilation_w, groups,
    batch_size, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off_h = pid // (width // BLOCK_SIZE)
    off_w = pid % (width // BLOCK_SIZE)
    h = off_h * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    w = off_w * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # Compute the input dimensions
    input_h = (height - 1) * stride_h + kernel_h - 2 * padding_h
    input_w = (width - 1) * stride_w + kernel_w - 2 * padding_w

    # Compute the output dimensions
    output_h = height * stride_h + 2 * padding_h - kernel_h + 1
    output_w = width * stride_w + 2 * padding_w - kernel_w + 1

    # Initialize output
    output = tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=tl.float32)

    # Iterate over the input channels
    for g in range(groups):
        # Compute the input channel offset
        in_channel_start = g * in_channels // groups
        in_channel_end = (g + 1) * in_channels // groups

        # Iterate over the output channels
        for o in range(out_channels // groups):
            # Compute the weight offset
            weight_offset = (g * out_channels // groups) * in_channels + o * in_channels
            weight = tl.load(weight_ptr + weight_offset + tl.arange(0, BLOCK_SIZE) * kernel_w + tl.arange(0, BLOCK_SIZE)[:, None] * kernel_w, mask=tl.arange(0, BLOCK_SIZE) < kernel_w)

            # Iterate over the input channels
            for i in range(in_channel_start, in_channel_end):
                # Compute the input offset
                input_offset = (i * input_h * input_w) + (h * input_w + w)
                input = tl.load(input_ptr + input_offset, mask=tl.arange(0, BLOCK_SIZE) < input_h)

                # Compute the output
                output += tl.dot(input, weight)

    # Apply bias
    if bias_ptr is not None:
        bias = tl.load(bias_ptr + tl.arange(0, BLOCK_SIZE), mask=tl.arange(0, BLOCK_SIZE) < out_channels // groups)
        output += bias

    # Store the output
    output_ptr[pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)] = output

# Triton kernel launcher
def conv_transpose2d_launcher(
    input, output, weight, bias,
    in_channels, out_channels, kernel_h, kernel_w,
    stride_h, stride_w, padding_h, padding_w,
    dilation_h, dilation_w, groups,
    batch_size, height, width
):
    # Compute the output dimensions
    output_h = height * stride_h + 2 * padding_h - kernel_h + 1
    output_w = width * stride_w + 2 * padding_w - kernel_w + 1

    # Compute the grid size
    grid_size = (output_w // 128 + 1) * (output_h // 128 + 1)

    # Launch the kernel
    conv_transpose2d_kernel[grid_size, 128](input, output, weight, bias,
                                             in_channels, out_channels, kernel_h, kernel_w,
                                             stride_h, stride_w, padding_h, padding_w,
                                             dilation_h, dilation_w, groups,
                                             batch_size, height, width)

# Custom CUDA C++ kernel for 2D transposed convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void conv_transpose2d_kernel(
    const half* input, half* output, const half* weight, const half* bias,
    int in_channels, int out_channels, int kernel_h, int kernel_w,
    int stride_h, int stride_w, int padding_h, int padding_w,
    int dilation_h, int dilation_w, int groups,
    int batch_size, int height, int width)
{
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int off_h = pid / (width * 128);
    int off_w = (pid % (width * 128)) / 128;
    int h = off_h * 128 + threadIdx.y;
    int w = off_w * 128 + threadIdx.x;

    int input_h = (height - 1) * stride_h + kernel_h - 2 * padding_h;
    int input_w = (width - 1) * stride_w + kernel_w - 2 * padding_w;

    int output_h = height * stride_h + 2 * padding_h - kernel_h + 1;
    int output_w = width * stride_w + 2 * padding_w - kernel_w + 1;

    float32_t output_val = 0.0f;

    for (int g = 0; g < groups; ++g) {
        int in_channel_start = g * in_channels / groups;
        int in_channel_end = (g + 1) * in_channels / groups;

        for (int o = 0; o < out_channels / groups; ++o) {
            int weight_offset = (g * out_channels / groups) * in_channels + o * in_channels;
            float32_t weight_val = 0.0f;
            for (int kh = 0; kh < kernel_h; ++kh) {
                for (int kw = 0; kw < kernel_w; ++kw) {
                    int weight_idx = weight_offset + kh * kernel_w + kw;
                    weight_val += __half2float(weight[weight_idx]);
                }
            }

            for (int i = in_channel_start; i < in_channel_end; ++i) {
                int input_offset = i * input_h * input_w + h * input_w + w;
                float32_t input_val = 0.0f;
                for (int kh = 0; kh < kernel_h; ++kh) {
                    for (int kw = 0; kw < kernel_w; ++kw) {
                        int input_idx = input_offset + kh * input_w + kw;
                        input_val += __half2float(input[input_idx]);
                    }
                }

                output_val += input_val * weight_val;
            }
        }
    }

    if (bias != nullptr) {
        int bias_idx = pid % (out_channels / groups);
        output_val += __half2float(bias[bias_idx]);
    }

    output[pid] = __float2half(output_val);
}
"""

# Load the CUDA C++ kernel
conv_transpose2d_cuda = load_inline(
    name="conv_transpose2d_cuda",
    cpp_sources=cpp_sources,
    cuda_sources="",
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
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels // groups, kernel_size[0], kernel_size[1], dtype=torch.bfloat16))
        if bias:
            self.bias = nn.Parameter(torch.randn(out_channels, dtype=torch.bfloat16))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure input is in bfloat16
        x = x.to(torch.bfloat16)

        # Get input dimensions
        batch_size, in_channels, height, width = x.shape
        kernel_h, kernel_w = self.kernel_size
        stride_h, stride_w = self.stride
        padding_h, padding_w = self.padding
        dilation_h, dilation_w = self.dilation

        # Compute output dimensions
        output_h = height * stride_h + 2 * padding_h - kernel_h + 1
        output_w = width * stride_w + 2 * padding_w - kernel_w + 1

        # Initialize output
        output = torch.empty((batch_size, self.out_channels, output_h, output_w), dtype=torch.bfloat16, device=x.device)

        # Launch the kernel
        if torch.cuda.is_available():
            # Use CUDA C++ kernel
            conv_transpose2d_cuda(
                input=x, output=output, weight=self.weight, bias=self.bias,
                in_channels=self.in_channels, out_channels=self.out_channels, kernel_h=kernel_h, kernel_w=kernel_w,
                stride_h=stride_h, stride_w=stride_w, padding_h=padding_h, padding_w=padding_w,
                dilation_h=dilation_h, dilation_w=dilation_w, groups=self.groups,
                batch_size=batch_size, height=height, width=width
            )
        else:
            # Fallback to Triton kernel
            conv_transpose2d_launcher(
                input=x, output=output, weight=self.weight, bias=self.bias,
                in_channels=self.in_channels, out_channels=self.out_channels, kernel_h=kernel_h, kernel_w=kernel_w,
                stride_h=stride_h, stride_w=stride_w, padding_h=padding_h, padding_w=padding_w,
                dilation_h=dilation_h, dilation_w=dilation_w, groups=self.groups,
                batch_size=batch_size, height=height, width=width
            )

        return output