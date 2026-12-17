import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for transposed convolution
@triton.jit
def transposed_conv_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, kernel_size, stride,
    batch_size, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position within the block
    pid = tl.program_id(axis=0)
    block_id = pid // (width // BLOCK_SIZE)
    block_idx = pid % (width // BLOCK_SIZE)

    # Compute the offset in the output
    offset = block_id * BLOCK_SIZE + block_idx * BLOCK_SIZE
    offset = tl.arange(0, BLOCK_SIZE) + offset

    # Load input and compute output
    input = tl.load(input_ptr + offset, mask=offset < height * width * in_channels, other=0.0)
    output = tl.dot(input, tl.arange(0, in_channels), axis=1)
    tl.store(output_ptr + offset, output)

# Triton kernel for GELU
@triton.jit
def gelu_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, kernel_size, stride,
    batch_size, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position within the block
    pid = tl.program_id(axis=0)
    block_id = pid // (width // BLOCK_SIZE)
    block_idx = pid % (width // BLOCK_SIZE)

    # Compute the offset in the output
    offset = block_id * BLOCK_SIZE + block_idx * BLOCK_SIZE
    offset = tl.arange(0, BLOCK_SIZE) + offset

    # Load input and compute GELU
    input = tl.load(input_ptr + offset, mask=offset < height * width * in_channels, other=0.0)
    output = input * tl.math.erf(input * 0.7071) * 0.5 + input
    tl.store(output_ptr + offset, output)

# Triton kernel for GroupNorm
@triton.jit
def group_norm_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, kernel_size, stride,
    batch_size, height, width,
    num_groups, eps,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position within the block
    pid = tl.program_id(axis=0)
    block_id = pid // (width // BLOCK_SIZE)
    block_idx = pid % (width // BLOCK_SIZE)

    # Compute the offset in the output
    offset = block_id * BLOCK_SIZE + block_idx * BLOCK_SIZE
    offset = tl.arange(0, BLOCK_SIZE) + offset

    # Load input and compute GroupNorm
    input = tl.load(input_ptr + offset, mask=offset < height * width * in_channels, other=0.0)
    mean = tl.sum(input) / (width * height)
    var = tl.sum((input - mean) ** 2) / (width * height)
    output = (input - mean) / tl.sqrt(var + eps) * 6.0 + 0.0
    tl.store(output_ptr + offset, output)

# Custom CUDA C++ kernel for transposed convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <math_constants.h>

__global__ void transposed_conv_kernel(
    const float* input, float* output,
    int in_channels, int out_channels, int kernel_size, int stride,
    int batch_size, int height, int width
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= width * height * in_channels) return;

    int channel = idx % in_channels;
    int pos = idx / in_channels;
    int row = pos / width;
    int col = pos % width;

    float val = input[idx];
    output[idx] = val;
}
"""

# Custom CUDA C++ kernel for GELU
cpp_sources += """
__global__ void gelu_kernel(
    const float* input, float* output,
    int in_channels, int out_channels, int kernel_size, int stride,
    int batch_size, int height, int width
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= width * height * in_channels) return;

    float val = input[idx];
    float output_val = val * erf(val * 0.7071f) * 0.5f + val;
    output[idx] = output_val;
}
"""

# Custom CUDA C++ kernel for GroupNorm
cpp_sources += """
__global__ void group_norm_kernel(
    const float* input, float* output,
    int in_channels, int out_channels, int kernel_size, int stride,
    int batch_size, int height, int width,
    int num_groups, float eps
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= width * height * in_channels) return;

    int channel = idx % in_channels;
    int pos = idx / in_channels;
    int row = pos / width;
    int col = pos % width;

    float val = input[idx];
    float mean = 0.0f;
    float var = 0.0f;

    for (int i = 0; i < width * height; ++i) {
        mean += input[i];
        var += (input[i] - mean) * (input[i] - mean);
    }

    mean /= (width * height);
    var /= (width * height);

    output[idx] = (val - mean) / sqrtf(var + eps) * 6.0f + 0.0f;
}
"""

# Load the CUDA C++ kernels
load_inline(
    name="custom_kernels",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["transposed_conv_kernel", "gelu_kernel", "group_norm_kernel"],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, groups, num_groups):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.groups = groups
        self.num_groups = num_groups
        self.eps = 1e-5

    def forward(self, x):
        # Transposed Convolution
        batch_size, in_channels, height, width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = self.stride

        # Allocate output
        output = torch.empty_like(x)

        # Launch transposed convolution kernel
        grid = (width * height * in_channels + 255) // 256
        transposed_conv_kernel[grid, 256](
            x.contiguous().data_ptr(), output.data_ptr(),
            in_channels, out_channels, kernel_size, stride,
            batch_size, height, width
        )

        # GELU
        gelu_output = torch.empty_like(output)
        grid = (width * height * in_channels + 255) // 256
        gelu_kernel[grid, 256](
            output.data_ptr(), gelu_output.data_ptr(),
            in_channels, out_channels, kernel_size, stride,
            batch_size, height, width
        )

        # GroupNorm
        group_norm_output = torch.empty_like(gelu_output)
        grid = (width * height * in_channels + 255) // 256
        group_norm_kernel[grid, 256](
            gelu_output.data_ptr(), group_norm_output.data_ptr(),
            in_channels, out_channels, kernel_size, stride,
            batch_size, height, width,
            self.num_groups, self.eps
        )

        return group_norm_output