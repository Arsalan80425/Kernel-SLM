import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 3D transposed convolution
@triton.jit
def conv_transpose_kernel(
    in_ptr, out_ptr, bias_ptr,
    in_channels, out_channels, kernel_size, stride, padding, output_padding,
    batch_size, depth, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the 3D index
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x, y, z = offset // (width * height), (offset // width) % height, offset % width

    # Compute the output indices
    out_z = z + output_padding
    out_y = y
    out_x = x
    out_depth = out_z + 2 * padding
    out_height = out_y + 2 * padding
    out_width = out_x + 2 * padding

    # Compute the input indices
    in_z = out_z - (kernel_size - 1)
    in_y = out_y - (kernel_size - 1)
    in_x = out_x - (kernel_size - 1)

    # Check if the input indices are valid
    if in_z < 0 or in_y < 0 or in_x < 0 or in_z >= depth or in_y >= height or in_x >= width:
        return

    # Compute the input offset
    in_offset = (in_z * height + in_y) * width + in_x
    in_offset = in_offset * in_channels + (out_x * height + out_y) * width + out_z
    in_offset = in_offset * batch_size

    # Load input and bias
    in_val = tl.load(in_ptr + in_offset, mask=in_offset < in_channels * depth * height * width * batch_size)
    bias_val = tl.load(bias_ptr + (out_x * height + out_y) * width + out_z, mask=(out_x * height + out_y) * width + out_z < out_channels * 1 * 1 * 1)

    # Compute output
    out_val = in_val + bias_val
    out_val = out_val + in_val
    out_val = out_val * in_val
    out_val = out_val + in_val

    # Store output
    out_offset = (out_z * height + out_y) * width + out_x
    out_offset = out_offset * out_channels + (out_x * height + out_y) * width + out_z
    out_offset = out_offset * batch_size
    tl.store(out_ptr + out_offset, out_val)

# Custom CUDA C++ kernel for 3D transposed convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <stdio.h>

__global__ void conv_transpose_kernel(
    const float* in, float* out, const float* bias,
    int in_channels, int out_channels, int kernel_size, int stride, int padding, int output_padding,
    int batch_size, int depth, int height, int width
) {
    int z = threadIdx.z;
    int y = threadIdx.y;
    int x = threadIdx.x;
    int block_id = blockIdx.x;
    int block_offset = block_id * blockDim.z * blockDim.y * blockDim.x;

    int out_z = z + output_padding;
    int out_y = y;
    int out_x = x;
    int in_z = out_z - (kernel_size - 1);
    int in_y = out_y - (kernel_size - 1);
    int in_x = out_x - (kernel_size - 1);

    if (in_z < 0 || in_y < 0 || in_x < 0 || in_z >= depth || in_y >= height || in_x >= width) {
        return;
    }

    int in_offset = (in_z * height + in_y) * width + in_x;
    in_offset = in_offset * in_channels + (out_x * height + out_y) * width + out_z;
    in_offset = in_offset * batch_size;

    float in_val = in[in_offset];
    float bias_val = bias[(out_x * height + out_y) * width + out_z];

    float out_val = in_val + bias_val;
    out_val = out_val + in_val;
    out_val = out_val * in_val;
    out_val = out_val + in_val;

    int out_offset = (out_z * height + out_y) * width + out_x;
    out_offset = out_offset * out_channels + (out_x * height + out_y) * width + out_z;
    out_offset = out_offset * batch_size;

    out[out_offset] = out_val;
}
"""

# Load the CUDA C++ kernel
conv_transpose_kernel_cuda = load_inline(
    name="conv_transpose_kernel",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["conv_transpose_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.bias_shape = bias_shape
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        # Cast input to BF16
        x = x.to(torch.bfloat16)
        # Cast bias to BF16
        bias = self.bias.to(torch.bfloat16)
        # Cast output to FP32 for accumulation
        out = torch.zeros_like(x, dtype=torch.float32)

        # Launch Triton kernel
        grid = (x.shape[0] * x.shape[2] * x.shape[3] * x.shape[4] + 1023) // 1024
        conv_transpose_kernel[grid, (16, 16, 16)](
            x.data_ptr(), out.data_ptr(), bias.data_ptr(),
            self.in_channels, self.out_channels, self.kernel_size, self.stride, self.padding, self.output_padding,
            x.shape[0], x.shape[2], x.shape[3], x.shape[4],
            1024
        )

        # Cast output back to BF16
        out = out.to(torch.bfloat16)
        return out