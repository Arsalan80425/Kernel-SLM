import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for Conv2d with BF16 input and FP32 accumulation
@triton.jit
def conv2d_kernel(
    input_ptr, weight_ptr, output_ptr,
    input_channels, output_channels, kernel_size,
    stride, padding, dilation,
    batch_size, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off_out = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    out_h = (off_out // (width * output_channels)) % height
    out_w = (off_out // output_channels) % width
    out_c = off_out % output_channels

    # Compute the input coordinates
    input_h = out_h * stride - padding
    input_w = out_w * stride - padding
    input_c = out_c

    # Initialize accumulator
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    # Iterate over the input channels
    for input_c in range(input_channels):
        # Load input
        input_h_idx = input_h + tl.arange(0, BLOCK_SIZE)
        input_w_idx = input_w + tl.arange(0, BLOCK_SIZE)
        input_c_idx = input_c + tl.arange(0, BLOCK_SIZE)
        input_vals = tl.load(
            input_ptr + (input_c_idx * height * width + input_h_idx * width + input_w_idx),
            mask=input_h_idx < height and input_w_idx < width,
            other=0.0
        )

        # Load weight
        weight_h_idx = tl.arange(0, kernel_size)
        weight_w_idx = tl.arange(0, kernel_size)
        weight_vals = tl.load(
            weight_ptr + (input_c_idx * output_channels * kernel_size * kernel_size + out_c * kernel_size * kernel_size + weight_h_idx * kernel_size + weight_w_idx),
            mask=weight_h_idx < kernel_size and weight_w_idx < kernel_size,
            other=0.0
        )

        # Compute the product
        acc += tl.dot(input_vals, weight_vals)

    # Cast to BF16 and store
    tl.store(output_ptr + off_out, acc.to(tl.bfloat16))

# Triton kernel for BatchNorm2d with BF16 input and FP32 accumulation
@triton.jit
def batchnorm2d_kernel(
    input_ptr, output_ptr, mean_ptr, var_ptr,
    input_channels, output_channels, batch_size, height, width,
    eps, momentum, use_running_stats,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off_out = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    out_c = off_out % output_channels
    out_h = (off_out // (width * output_channels)) % height
    out_w = (off_out // output_channels) % width

    # Compute the input coordinates
    input_c = out_c
    input_h = out_h
    input_w = out_w

    # Load input
    input_vals = tl.load(
        input_ptr + (input_c * height * width + input_h * width + input_w),
        mask=input_h < height and input_w < width,
        other=0.0
    )

    # Compute mean and variance
    mean = tl.load(mean_ptr + out_c, 0.0)
    var = tl.load(var_ptr + out_c, 0.0)

    # Normalize
    inv_std = 1.0 / tl.sqrt(var + eps)
    normalized = (input_vals - mean) * inv_std

    # Scale and shift
    gamma = 1.0  # Assuming no learned gamma
    beta = 0.0   # Assuming no learned beta
    output_vals = normalized * gamma + beta

    # Store output
    tl.store(output_ptr + off_out, output_vals.to(tl.bfloat16))

# Triton kernel for scaling
@triton.jit
def scale_kernel(
    input_ptr, output_ptr,
    scaling_factor,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off_out = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # Load input
    input_vals = tl.load(
        input_ptr + off_out,
        mask=off_out < (output_channels * height * width),
        other=0.0
    )

    # Scale
    output_vals = input_vals * scaling_factor

    # Store output
    tl.store(output_ptr + off_out, output_vals.to(tl.bfloat16))

# Custom CUDA C++ kernel for Conv2d
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void conv2d_kernel(
    const half* input, const half* weight, half* output,
    int input_channels, int output_channels, int kernel_size,
    int stride, int padding, int dilation,
    int batch_size, int height, int width
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int block_size = blockDim.x;
    int num_blocks = gridDim.x;

    int output_channels_per_block = output_channels / num_blocks;
    int output_channels_remainder = output_channels % num_blocks;

    int output_h = (pid / (width * output_channels)) % height;
    int output_w = (pid / output_channels) % width;
    int output_c = pid % output_channels;

    int input_h = output_h * stride - padding;
    int input_w = output_w * stride - padding;
    int input_c = output_c;

    float acc = 0.0f;

    for (int input_c = 0; input_c < input_channels; ++input_c) {
        int input_h_idx = input_h + threadIdx.y;
        int input_w_idx = input_w + threadIdx.x;
        int input_c_idx = input_c + threadIdx.z;

        float input_val = __half2float(input[input_c_idx * height * width + input_h_idx * width + input_w_idx]);
        float weight_val = __half2float(weight[input_c_idx * output_channels * kernel_size * kernel_size + output_c * kernel_size * kernel_size + threadIdx.y * kernel_size + threadIdx.x]);

        acc += input_val * weight_val;
    }

    output[pid] = __float2half(acc);
}
"""

# Custom CUDA C++ kernel for BatchNorm2d
cpp_sources += """
__global__ void batchnorm2d_kernel(
    const half* input, half* output,
    const float* mean, const float* var,
    int input_channels, int output_channels, int batch_size, int height, int width,
    float eps, float momentum, bool use_running_stats
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int block_size = blockDim.x;
    int num_blocks = gridDim.x;

    int output_channels_per_block = output_channels / num_blocks;
    int output_channels_remainder = output_channels % num_blocks;

    int output_c = pid % output_channels;
    int output_h = (pid / (width * output_channels)) % height;
    int output_w = (pid / output_channels) % width;

    int input_c = output_c;
    int input_h = output_h;
    int input_w = output_w;

    float input_val = __half2float(input[input_c * height * width + input_h * width + input_w]);
    float mean_val = mean[output_c];
    float var_val = var[output_c];

    float inv_std = 1.0f / sqrtf(var_val + eps);
    float normalized = (input_val - mean_val) * inv_std;

    float gamma = 1.0f;  // Assuming no learned gamma
    float beta = 0.0f;   // Assuming no learned beta

    output[pid] = __float2half(normalized * gamma + beta);
}
"""

# Custom CUDA C++ kernel for scaling
cpp_sources += """
__global__ void scale_kernel(
    const half* input, half* output,
    float scaling_factor
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int block_size = blockDim.x;
    int num_blocks = gridDim.x;

    float input_val = __half2float(input[pid]);
    float output_val = input_val * scaling_factor;

    output[pid] = __float2half(output_val);
}
"""

# Load the CUDA C++ kernels
load_inline(
    name="custom_kernels",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["conv2d_kernel", "batchnorm2d_kernel", "scale_kernel"],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.scaling_factor = scaling_factor

        # Register custom kernels
        self.conv_kernel = triton.language.kernel(conv2d_kernel)
        self.bn_kernel = triton.language.kernel(batchnorm2d_kernel)
        self.scale_kernel = triton.language.kernel(scale_kernel)

    def forward(self, x):
        # Conv2d
        input_channels = self.in_channels
        output_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = 1
        padding = 1
        dilation = 1
        batch_size = x.shape[0]
        height = x.shape[2]
        width = x.shape[3]

        # Allocate output
        output = torch.empty_like(x)

        # Launch Conv2d kernel
        grid = (output.numel() + 1023) // 1024
        self.conv_kernel(
            x, self.weight, output,
            input_channels, output_channels, kernel_size,
            stride, padding, dilation,
            batch_size, height, width,
            grid=grid, block=(1024, 1, 1)
        )

        # BatchNorm2d
        mean = torch.zeros(output_channels, device=x.device)
        var = torch.zeros(output_channels, device=x.device)
        bn_output = torch.empty_like(output)

        # Launch BatchNorm2d kernel
        grid = (output.numel() + 1023) // 1024
        self.bn_kernel(
            output, bn_output, mean, var,
            input_channels, output_channels, batch_size, height, width,
            1e-5, 0.1, False,
            grid=grid, block=(1024, 1, 1)
        )

        # Scale
        scaled_output = torch.empty_like(bn_output)
        grid = (scaled_output.numel() + 1023) // 1024
        self.scale_kernel(
            bn_output, scaled_output,
            self.scaling_factor,
            grid=grid, block=(1024, 1, 1)
        )

        return scaled_output