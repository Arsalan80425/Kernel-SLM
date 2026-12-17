import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 3D convolution
@triton.jit
def conv3d_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, kernel_size,
    stride, padding,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE
    # Compute the position in the input
    input_pos = offset + tl.arange(0, BLOCK_SIZE)
    # Compute the position in the output
    output_pos = input_pos // (out_channels * kernel_size * kernel_size * kernel_size)
    # Compute the position in the input
    input_pos = input_pos % (out_channels * kernel_size * kernel_size * kernel_size)
    # Compute the input channel
    input_channel = input_pos // (kernel_size * kernel_size * kernel_size)
    # Compute the input position in the kernel
    input_pos = input_pos % (kernel_size * kernel_size * kernel_size)
    # Compute the input position in the kernel
    input_z = input_pos // (kernel_size * kernel_size)
    input_y = (input_pos % (kernel_size * kernel_size)) // kernel_size
    input_x = input_pos % kernel_size
    # Compute the output position
    output_z = (output_pos // (out_channels * kernel_size * kernel_size)) // kernel_size
    output_y = (output_pos // (out_channels * kernel_size)) % kernel_size
    output_x = output_pos % kernel_size
    # Compute the input position
    input_z = input_z + output_z * stride
    input_y = input_y + output_y * stride
    input_x = input_x + output_x * stride
    # Compute the input position
    input_z = input_z + padding
    input_y = input_y + padding
    input_x = input_x + padding
    # Compute the input position
    input_pos = input_z * (in_channels * kernel_size * kernel_size) + input_y * (in_channels * kernel_size) + input_x * in_channels + input_channel
    # Load input
    input_val = tl.load(input_ptr + input_pos, mask=input_pos < in_channels * kernel_size * kernel_size * kernel_size, other=0.0)
    # Compute the output
    output_val = input_val * 0.5 * (1.0 + tl.math.tanh(0.5 * input_val))
    # Store output
    output_pos = output_z * (out_channels * kernel_size * kernel_size) + output_y * (out_channels * kernel_size) + output_x * out_channels + output_pos % out_channels
    tl.store(output_ptr + output_pos, output_val)

# Triton kernel for Mish activation
@triton.jit
def mish_kernel(
    input_ptr, output_ptr,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE
    input_pos = offset + tl.arange(0, BLOCK_SIZE)
    input_val = tl.load(input_ptr + input_pos, mask=input_pos < input_ptr.shape[0], other=0.0)
    output_val = input_val * 0.5 * (1.0 + tl.math.tanh(0.5 * input_val))
    tl.store(output_ptr + input_pos, output_val)

# Triton kernel for Tanh activation
@triton.jit
def tanh_kernel(
    input_ptr, output_ptr,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE
    input_pos = offset + tl.arange(0, BLOCK_SIZE)
    input_val = tl.load(input_ptr + input_pos, mask=input_pos < input_ptr.shape[0], other=0.0)
    output_val = tl.math.tanh(input_val)
    tl.store(output_ptr + input_pos, output_val)

# Custom CUDA C++ extension for 3D convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <cmath>

__global__ void conv3d_kernel(
    const float* input,
    float* output,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int batch_size,
    int D,
    int H,
    int W,
    int D_out,
    int H_out,
    int W_out
) {
    int batch = blockIdx.x;
    int out_z = blockIdx.y;
    int out_y = blockIdx.z;
    int out_x = threadIdx.x;
    int out_channel = threadIdx.y;
    int in_channel = threadIdx.z;

    int input_z = out_z * stride + padding;
    int input_y = out_y * stride + padding;
    int input_x = out_x * stride + padding;

    int output_z = out_z;
    int output_y = out_y;
    int output_x = out_x;

    int input_offset = batch * in_channels * D * H * W;
    int output_offset = batch * out_channels * D_out * H_out * W_out;

    int input_z_offset = input_z * H * W;
    int input_y_offset = input_y * W;
    int input_x_offset = input_x;

    int input_pos = input_offset + in_channel * D * H * W + input_z_offset + input_y_offset + input_x_offset;
    float val = input[input_pos];

    int output_pos = output_offset + out_channel * D_out * H_out * W_out + output_z * H_out * W_out + output_y * W_out + output_x;
    output[output_pos] = val * 0.5 * (1.0 + tanh(0.5 * val));
}
"""

cuda_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <cmath>

__global__ void mish_kernel(
    const float* input,
    float* output,
    int size
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < size) {
        float val = input[idx];
        output[idx] = val * 0.5 * (1.0 + tanh(0.5 * val));
    }
}

__global__ void tanh_kernel(
    const float* input,
    float* output,
    int size
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < size) {
        float val = input[idx];
        output[idx] = tanh(val);
    }
}
"""

# Load the CUDA C++ extension
model_new = load_inline(
    name="model_new",
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    functions=["conv3d_kernel", "mish_kernel", "tanh_kernel"],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x):
        # 3D Convolution
        batch_size, in_channels, D, H, W = x.shape
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding
        out_channels = self.out_channels

        D_out = (D + 2 * padding - kernel_size) // stride + 1
        H_out = (H + 2 * padding - kernel_size) // stride + 1
        W_out = (W + 2 * padding - kernel_size) // stride + 1

        output = torch.empty((batch_size, out_channels, D_out, H_out, W_out), dtype=x.dtype, device=x.device)

        # Launch 3D Convolution kernel
        grid = (batch_size, D_out, H_out, W_out)
        model_new.conv3d_kernel[grid, (out_channels, in_channels, kernel_size)](
            x.data_ptr(), output.data_ptr(),
            in_channels, out_channels, kernel_size,
            stride, padding,
            128, 1
        )

        # Mish activation
        output = output.view(-1)
        grid_mish = (output.numel() + 128 - 1) // 128
        model_new.mish_kernel[grid_mish, (128)](output.data_ptr(), output.data_ptr(), output.numel())

        # Tanh activation
        grid_tanh = (output.numel() + 128 - 1) // 128
        model_new.tanh_kernel[grid_tanh, (128)](output.data_ptr(), output.data_ptr(), output.numel())

        return output.view(batch_size, out_channels, D_out, H_out, W_out)