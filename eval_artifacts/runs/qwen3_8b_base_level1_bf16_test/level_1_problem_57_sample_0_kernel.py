import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for transposed convolution
@triton.jit
def transposed_conv_kernel(
    input_ptr, output_ptr, weight_ptr, bias_ptr,
    in_channels, out_channels, kernel_size, stride, padding, output_padding,
    batch_size, height, width, out_height, out_width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off_out = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    off_out = tl.reshape(off_out, (BLOCK_SIZE, 1))
    out_idx = (out_idx // out_width) * out_width + (out_idx % out_width)
    out_idx = tl.reshape(out_idx, (BLOCK_SIZE, 1))
    out_idx = tl.broadcast_to(out_idx, (BLOCK_SIZE, out_channels))
    out_idx = tl.reshape(out_idx, (BLOCK_SIZE * out_channels, 1))

    # Compute the corresponding input indices
    input_idx = tl.reshape(out_idx, (BLOCK_SIZE, out_channels))
    input_idx = input_idx // in_channels
    input_idx = input_idx * in_channels + tl.arange(0, in_channels)
    input_idx = tl.reshape(input_idx, (BLOCK_SIZE, out_channels, in_channels))
    input_idx = tl.reshape(input_idx, (BLOCK_SIZE * out_channels, in_channels))

    # Load weights
    weight_idx = tl.reshape(tl.arange(0, out_channels), (1, out_channels))
    weight_idx = tl.broadcast_to(weight_idx, (in_channels, out_channels))
    weight_idx = tl.reshape(weight_idx, (in_channels * out_channels, 1))
    weight_idx = tl.reshape(weight_idx, (in_channels * out_channels, 1))
    weight = tl.load(weight_ptr + weight_idx, mask=tl.arange(0, in_channels * out_channels) < in_channels * out_channels, other=0.0)

    # Compute the input indices for each output position
    input_idx = input_idx + tl.arange(0, in_channels) * out_channels
    input_idx = tl.reshape(input_idx, (BLOCK_SIZE * out_channels, in_channels))
    input_idx = tl.reshape(input_idx, (BLOCK_SIZE, out_channels, in_channels))

    # Compute the input indices for each output position
    input_idx = input_idx + tl.arange(0, in_channels) * out_channels
    input_idx = tl.reshape(input_idx, (BLOCK_SIZE * out_channels, in_channels))
    input_idx = tl.reshape(input_idx, (BLOCK_SIZE, out_channels, in_channels))

    # Load input
    input = tl.load(input_ptr + input_idx, mask=tl.arange(0, BLOCK_SIZE) < BLOCK_SIZE, other=0.0)

    # Compute the output
    output = tl.dot(input, weight)
    if bias_ptr is not None:
        output += tl.load(bias_ptr + tl.arange(0, out_channels), mask=tl.arange(0, out_channels) < out_channels, other=0.0)

    # Store output
    tl.store(output_ptr + off_out, output, mask=tl.arange(0, BLOCK_SIZE) < BLOCK_SIZE)

# Triton kernel launcher
def transposed_conv_launcher(
    input, output, weight, bias,
    in_channels, out_channels, kernel_size, stride, padding, output_padding,
    batch_size, height, width, out_height, out_width,
    BLOCK_SIZE
):
    num_elements = out_height * out_width * out_channels
    num_warps = 4
    grid = (num_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
    transposed_conv_kernel[grid, num_warps](
        input, output, weight, bias,
        in_channels, out_channels, kernel_size, stride, padding, output_padding,
        batch_size, height, width, out_height, out_width,
        BLOCK_SIZE
    )

# Custom CUDA C++ kernel for transposed convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void transposed_conv_kernel(
    const half* input, half* output, const half* weight, const half* bias,
    int in_channels, int out_channels, int kernel_size, int stride, int padding, int output_padding,
    int batch_size, int height, int width, int out_height, int out_width
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= out_height * out_width * out_channels) return;

    int out_y = idx / (out_width * out_channels);
    int out_x = (idx % (out_width * out_channels)) / out_channels;
    int ch = idx % out_channels;

    int in_y = out_y * stride - padding;
    int in_x = out_x * stride - padding;

    float sum = 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
        for (int i = 0; i < kernel_size; ++i) {
            int in_y_idx = in_y + k;
            int in_x_idx = in_x + i;
            if (in_y_idx >= 0 && in_y_idx < height && in_x_idx >= 0 && in_x_idx < width) {
                int in_idx = in_y_idx * width + in_x_idx;
                int w_idx = k * kernel_size + i;
                float val = __half2float(input[in_idx * in_channels + ch]);
                float w = __half2float(weight[w_idx * out_channels + ch]);
                sum += val * w;
            }
        }
    }

    if (bias) {
        sum += __half2float(bias[ch]);
    }

    output[idx] = __float2half(sum);
}
"""

# Load the CUDA C++ kernel
conv_kernel = load_inline(
    name="transposed_conv",
    cpp_sources=cpp_sources,
    cuda_sources=[],
    functions=["transposed_conv_kernel"],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.groups = groups
        self.bias = bias

        # Initialize weights and bias
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size, dtype=torch.bfloat16))
        if bias:
            self.bias = nn.Parameter(torch.randn(out_channels, dtype=torch.bfloat16))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, in_channels, height, width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding
        output_padding = self.output_padding
        groups = self.groups
        bias = self.bias

        # Compute output dimensions
        out_height = (height - 1) * stride + kernel_size - 2 * padding + output_padding
        out_width = (width - 1) * stride + kernel_size - 2 * padding + output_padding

        # Initialize output
        output = torch.empty((batch_size, out_channels, out_height, out_width), dtype=x.dtype, device=x.device)

        # Launch the kernel
        if self.weight.device.type == 'cuda':
            # Use CUDA C++ kernel
            conv_kernel(
                input=x.contiguous().view(-1, in_channels, height, width),
                output=output.contiguous().view(-1, out_channels, out_height, out_width),
                weight=self.weight.contiguous().view(out_channels, in_channels, kernel_size, kernel_size),
                bias=self.bias,
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                output_padding=output_padding,
                batch_size=batch_size,
                height=height,
                width=width,
                out_height=out_height,
                out_width=out_width
            )
        else:
            # Fallback to PyTorch for CPU
            output = torch.nn.functional.conv_transpose2d(
                x, self.weight, self.bias, stride=stride, padding=padding, output_padding=output_padding, groups=groups
            )

        return output.view(batch_size, out_channels, out_height, out_width)