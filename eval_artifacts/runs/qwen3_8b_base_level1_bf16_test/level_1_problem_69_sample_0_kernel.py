import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for transposed convolution
@triton.jit
def transposed_conv_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels,
    kernel_h, kernel_w,
    stride_h, stride_w,
    padding_h, padding_w,
    output_padding_h, output_padding_w,
    dilation_h, dilation_w,
    batch_size, height_out, width_out,
    group,
    num_warps=4, num_stages=4
):
    # Each thread handles one output element
    pid = tl.program_id(0)
    # Compute the output position (n, c, h, w)
    n, c, h, w = pid // (out_channels * height_out * width_out), (pid // (height_out * width_out)) % out_channels, (pid // width_out) % height_out, pid % width_out

    # Compute the input position (n, g, c_in, h_in, w_in)
    # We need to compute the input indices that contribute to the output (h, w)
    # For transposed convolution, we need to reverse the process of regular convolution
    # We'll use the formula for transposed convolution to find the input indices

    # For each output position (h, w), find the corresponding input positions
    # We'll use the formula:
    # h_in = h - (kernel_h - 1) * dilation_h + padding_h
    # w_in = w - (kernel_w - 1) * dilation_w + padding_w
    # But we need to account for output padding as well

    # Compute the input height and width
    h_in = (h - (kernel_h - 1) * dilation_h + padding_h) // stride_h
    w_in = (w - (kernel_w - 1) * dilation_w + padding_w) // stride_w

    # Adjust for output padding
    h_in += output_padding_h
    w_in += output_padding_w

    # Ensure we are within the input bounds
    if h_in < 0 or w_in < 0 or h_in >= height_in or w_in >= width_in:
        # Skip this output element
        return

    # Compute the input channel index
    c_in = (c // out_channels) * (in_channels // group) + (c % (in_channels // group))

    # Compute the input offset
    input_offset = n * in_channels * height_in * width_in + c_in * height_in * width_in + h_in * width_in + w_in
    input_val = tl.load(input_ptr + input_offset, mask=tl.arange(0, 1) < 1, other=0.0)

    # Compute the output offset
    output_offset = n * out_channels * height_out * width_out + c * height_out * width_out + h * width_out + w
    tl.store(output_ptr + output_offset, input_val)

# Triton kernel launcher
def transposed_conv_launcher(
    input, output,
    in_channels, out_channels,
    kernel_h, kernel_w,
    stride_h, stride_w,
    padding_h, padding_w,
    output_padding_h, output_padding_w,
    dilation_h, dilation_w,
    batch_size, height_in, width_in,
    group
):
    # Compute output dimensions
    height_out = (height_in - 1) * stride_h - 2 * padding_h + kernel_h + output_padding_h
    width_out = (width_in - 1) * stride_w - 2 * padding_w + kernel_w + output_padding_w
    height_out = (height_out + stride_h - 1) // stride_h
    width_out = (width_out + stride_w - 1) // stride_w

    # Launch the kernel
    grid = (out_channels * height_out * width_out,)
    transposed_conv_kernel[grid, num_warps, num_stages](
        input, output,
        in_channels, out_channels,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        output_padding_h, output_padding_w,
        dilation_h, dilation_w,
        batch_size, height_out, width_out,
        group
    )

# Custom CUDA C++ kernel for transposed convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void transposed_conv_kernel(
    const half* input, half* output,
    int in_channels, int out_channels,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int output_padding_h, int output_padding_w,
    int dilation_h, int dilation_w,
    int batch_size, int height_out, int width_out,
    int group
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int n = pid / (out_channels * height_out * width_out);
    int c = (pid / (height_out * width_out)) % out_channels;
    int h = (pid / width_out) % height_out;
    int w = pid % width_out;

    int h_in = (h - (kernel_h - 1) * dilation_h + padding_h) / stride_h;
    int w_in = (w - (kernel_w - 1) * dilation_w + padding_w) / stride_w;
    h_in += output_padding_h;
    w_in += output_padding_w;

    if (h_in < 0 || w_in < 0 || h_in >= height_in || w_in >= width_in) {
        return;
    }

    int c_in = (c / out_channels) * (in_channels / group) + (c % (in_channels / group));
    int input_offset = n * in_channels * height_in * width_in + c_in * height_in * width_in + h_in * width_in + w_in;
    half val = input[input_offset];

    int output_offset = n * out_channels * height_out * width_out + c * height_out * width_out + h * width_out + w;
    output[output_offset] = val;
}
"""

# Load the CUDA C++ kernel
cuda_kernel = load_inline(
    name="transposed_conv_kernel",
    cpp_sources=cpp_sources,
    cuda_sources=[],
    functions=["transposed_conv_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), output_padding: tuple = (0, 0), dilation: tuple = (1, 1), groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.dilation = dilation
        self.groups = groups
        self.bias = bias
        self.weight = torch.nn.Parameter(torch.randn(out_channels, in_channels // groups, *kernel_size, dtype=torch.bfloat16))
        if bias:
            self.bias = torch.nn.Parameter(torch.randn(out_channels, dtype=torch.bfloat16))
        else:
            self.register_parameter('bias', None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, in_channels, height_in, width_in = x.shape
        kernel_h, kernel_w = self.kernel_size
        stride_h, stride_w = self.stride
        padding_h, padding_w = self.padding
        output_padding_h, output_padding_w = self.output_padding
        dilation_h, dilation_w = self.dilation
        group = self.groups

        # Compute output dimensions
        height_out = (height_in - 1) * stride_h - 2 * padding_h + kernel_h + output_padding_h
        width_out = (width_in - 1) * stride_w - 2 * padding_w + kernel_w + output_padding_w
        height_out = (height_out + stride_h - 1) // stride_h
        width_out = (width_out + stride_w - 1) // stride_w

        # Allocate output tensor
        output = torch.empty((batch_size, self.out_channels, height_out, width_out), dtype=x.dtype, device=x.device)

        # Launch the kernel
        if torch.cuda.is_available():
            # Use CUDA C++ kernel
            transposed_conv_kernel = cuda_kernel
            transposed_conv_kernel(
                input=x.contiguous().data_ptr(),
                output=output.contiguous().data_ptr(),
                in_channels=self.in_channels,
                out_channels=self.out_channels,
                kernel_h=kernel_h,
                kernel_w=kernel_w,
                stride_h=stride_h,
                stride_w=stride_w,
                padding_h=padding_h,
                padding_w=padding_w,
                output_padding_h=output_padding_h,
                output_padding_w=output_padding_w,
                dilation_h=dilation_h,
                dilation_w=dilation_w,
                batch_size=batch_size,
                height_in=height_in,
                width_in=width_in,
                group=group
            )
        else:
            # Fallback to Triton kernel
            transposed_conv_launcher(
                input=x,
                output=output,
                in_channels=self.in_channels,
                out_channels=self.out_channels,
                kernel_h=kernel_h,
                kernel_w=kernel_w,
                stride_h=stride_h,
                stride_w=stride_w,
                padding_h=padding_h,
                padding_w=padding_w,
                output_padding_h=output_padding_h,
                output_padding_w=output_padding_w,
                dilation_h=dilation_h,
                dilation_w=dilation_w,
                batch_size=batch_size,
                height_in=height_in,
                width_in=width_in,
                group=group
            )

        return output