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
    off_out = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    out_h = (off_out // (width * out_channels)) % height
    out_w = (off_out // out_channels) % width
    out_c = off_out % out_channels

    # Compute the input indices
    in_h = out_h * stride - padding
    in_w = out_w * stride - padding
    in_c = out_c

    # Initialize output
    output = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    # Iterate over the input channels
    for in_c in range(in_channels):
        # Compute the input offset
        in_offset = (in_c * height * width + in_h * width + in_w)
        in_ptr = input_ptr + in_offset

        # Load the input value
        val = tl.load(in_ptr, mask=tl.arange(0, BLOCK_SIZE) < height * width, other=0.0)

        # Accumulate into output
        output += val

    # Store the output
    tl.store(output_ptr + off_out, output)

# Custom CUDA C++ kernel for 2D convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void conv2d_kernel(
    const half* input,
    half* output,
    int in_channels, int out_channels, int kernel_size,
    int stride, int padding, int dilation,
    int batch_size, int height, int width
) {
    int batch = blockIdx.x;
    int out_c = blockIdx.y;
    int out_h = threadIdx.x;
    int out_w = threadIdx.y;

    int in_h = out_h * stride - padding;
    int in_w = out_w * stride - padding;

    float acc = 0.0f;

    for (int in_c = 0; in_c < in_channels; ++in_c) {
        int in_offset = in_c * height * width + in_h * width + in_w;
        float val = __half2float(input[in_offset]);
        acc += val;
    }

    output[batch * out_channels * height * width + out_c * height * width + out_h * width + out_w] = __float2half(acc);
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
        # Ensure input is in BF16
        x = x.to(torch.bfloat16)
        batch_size, in_channels, height, width = x.shape

        # Compute output dimensions
        out_h = (height + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1
        out_w = (width + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1

        # Allocate output
        output = torch.empty((batch_size, self.out_channels, out_h, out_w), dtype=torch.bfloat16, device=x.device)

        # Launch Triton kernel
        grid = (self.out_channels * out_h * out_w,)
        conv2d_kernel[grid, (self.kernel_size, self.kernel_size)](
            x.data_ptr(),
            output.data_ptr(),
            self.in_channels, self.out_channels, self.kernel_size,
            self.stride, self.padding, self.dilation,
            batch_size, height, width
        )

        return output