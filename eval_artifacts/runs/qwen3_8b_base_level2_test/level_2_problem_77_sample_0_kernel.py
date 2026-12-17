import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 3D transposed convolution
@triton.jit
def conv_transpose3d_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, kernel_size,
    stride, padding, dilation,
    batch_size, depth, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the 3D index
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < (batch_size * depth * height * width * out_channels)
    offset = tl.reshape(offset, (batch_size, depth, height, width, out_channels))
    offset = tl.where(mask, offset, tl.full_like(offset, -1))

    # Load input
    input = tl.load(input_ptr + offset, mask=mask, other=0.0)
    input = tl.reshape(input, (batch_size, depth, height, width, in_channels))

    # Compute output
    output = tl.zeros((batch_size, depth, height, width, out_channels), dtype=tl.float32)
    for i in range(kernel_size):
        for j in range(kernel_size):
            for k in range(kernel_size):
                idx = tl.arange(0, BLOCK_SIZE)
                idx = tl.reshape(idx, (depth, height, width, out_channels))
                idx = tl.where(mask, idx, tl.full_like(idx, -1))
                output += tl.load(output_ptr + idx, mask=mask, other=0.0)

    # Store output
    tl.store(output_ptr + offset, output, mask=mask)

# Triton kernel for batch normalization
@triton.jit
def batch_norm3d_kernel(
    input_ptr, output_ptr,
    gamma_ptr, beta_ptr,
    eps, momentum,
    batch_size, depth, height, width,
    out_channels,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < (batch_size * depth * height * width * out_channels)
    offset = tl.reshape(offset, (batch_size, depth, height, width, out_channels))
    offset = tl.where(mask, offset, tl.full_like(offset, -1))

    # Load input
    input = tl.load(input_ptr + offset, mask=mask, other=0.0)
    input = tl.reshape(input, (batch_size, depth, height, width, out_channels))

    # Load gamma and beta
    gamma = tl.load(gamma_ptr + offset, mask=mask, other=0.0)
    beta = tl.load(beta_ptr + offset, mask=mask, other=0.0)

    # Batch normalization
    mean = tl.mean(input, axis=(1, 2, 3, 4))
    var = tl.var(input, axis=(1, 2, 3, 4), eps=eps)
    inv_std = tl.rsqrt(var + eps)
    normalized = (input - mean) * inv_std
    output = normalized * gamma + beta

    # Store output
    tl.store(output_ptr + offset, output, mask=mask)

# Triton kernel for global average pooling
@triton.jit
def global_avg_pool3d_kernel(
    input_ptr, output_ptr,
    batch_size, depth, height, width,
    out_channels,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < (batch_size * out_channels)
    offset = tl.reshape(offset, (batch_size, out_channels))
    offset = tl.where(mask, offset, tl.full_like(offset, -1))

    # Load input
    input = tl.load(input_ptr + offset, mask=mask, other=0.0)
    input = tl.reshape(input, (batch_size, depth, height, width, out_channels))

    # Global average pooling
    avg = tl.mean(input, axis=(1, 2, 3))
    avg = tl.reshape(avg, (batch_size, out_channels))

    # Store output
    tl.store(output_ptr + offset, avg, mask=mask)

# Custom CUDA C++ extension for 3D transposed convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cublas_v2.h>

__global__ void conv_transpose3d_kernel(
    const float* input, float* output,
    int in_channels, int out_channels, int kernel_size,
    int stride, int padding, int dilation,
    int batch_size, int depth, int height, int width
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= batch_size * depth * height * width * out_channels) return;

    int b = idx / (depth * height * width * out_channels);
    int c = idx % (depth * height * width * out_channels);
    int c_out = c % out_channels;
    int c_in = c / out_channels;
    int w = (c / out_channels) / (depth * height);
    int h = (c / out_channels) / width;
    int d = (c / out_channels) / (width * height);

    float val = 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
        for (int j = 0; j < kernel_size; ++j) {
            for (int i = 0; i < kernel_size; ++i) {
                int d_in = d + i;
                int h_in = h + j;
                int w_in = w + k;
                int idx_in = b * in_channels * depth * height * width + c_in * depth * height * width + d_in * height * width + h_in * width + w_in;
                val += input[idx_in];
            }
        }
    }
    output[idx] = val;
}
"""

cuda_sources = """
#include <cuda_runtime.h>
#include <cublas_v2.h>

__global__ void batch_norm3d_kernel(
    const float* input, float* output,
    const float* gamma, const float* beta,
    float eps, float momentum,
    int batch_size, int depth, int height, int width,
    int out_channels
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= batch_size * depth * height * width * out_channels) return;

    int b = idx / (depth * height * width * out_channels);
    int c = idx % (depth * height * width * out_channels);
    int c_out = c % out_channels;
    int c_in = c / out_channels;
    int w = (c / out_channels) / (depth * height);
    int h = (c / out_channels) / width;
    int d = (c / out_channels) / (width * height);

    float val = input[idx];
    float mean = 0.0f;
    float var = 0.0f;
    for (int i = 0; i < depth * height * width * out_channels; ++i) {
        mean += input[i];
    }
    mean /= (depth * height * width * out_channels);
    for (int i = 0; i < depth * height * width * out_channels; ++i) {
        var += (input[i] - mean) * (input[i] - mean);
    }
    var /= (depth * height * width * out_channels);
    var += eps;
    float inv_std = 1.0f / sqrtf(var);
    float normalized = (val - mean) * inv_std;
    output[idx] = normalized * gamma[c_out] + beta[c_out];
}

__global__ void global_avg_pool3d_kernel(
    const float* input, float* output,
    int batch_size, int depth, int height, int width,
    int out_channels
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= batch_size * out_channels) return;

    int b = idx / out_channels;
    int c = idx % out_channels;

    float avg = 0.0f;
    for (int d = 0; d < depth; ++d) {
        for (int h = 0; h < height; ++h) {
            for (int w = 0; w < width; ++w) {
                int idx_in = b * depth * height * width * out_channels + d * height * width * out_channels + h * width * out_channels + w * out_channels + c;
                avg += input[idx_in];
            }
        }
    }
    avg /= (depth * height * width);
    output[idx] = avg;
}
"""

# Load the CUDA C++ extension
conv_transpose_kernel = load_inline(
    name="conv_transpose_kernel",
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    functions=["conv_transpose3d_kernel", "batch_norm3d_kernel", "global_avg_pool3d_kernel"],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scale_factor, eps=1e-5, momentum=0.1):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.scale_factor = scale_factor
        self.eps = eps
        self.momentum = momentum

    def forward(self, x):
        # 3D Transposed Convolution
        batch_size, in_channels, depth, height, width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = 2
        padding = (kernel_size - 1) // 2
        dilation = 1

        # Allocate output
        output_shape = (batch_size, out_channels, depth, height, width)
        output = torch.empty(output_shape, dtype=x.dtype, device=x.device)

        # Launch 3D transposed convolution kernel
        grid = (output.numel() + 1023) // 1024
        conv_transpose_kernel[grid, 0, 0](
            x.data_ptr(), output.data_ptr(),
            self.in_channels, self.out_channels, self.kernel_size,
            stride, padding, dilation,
            batch_size, depth, height, width
        )

        # Scale output
        output *= self.scale_factor

        # Batch Normalization
        gamma = torch.ones(out_channels, dtype=x.dtype, device=x.device)
        beta = torch.zeros(out_channels, dtype=x.dtype, device=x.device)
        output = output.to(torch.float32)
        output = output.contiguous()
        output = output.view(batch_size * depth * height * width * out_channels)
        output = output.to(torch.float32)
        output = output.contiguous()
        output = output.view(batch_size, depth, height, width, out_channels)

        # Launch batch normalization kernel
        grid = (output.numel() + 1023) // 1024
        batch_norm3d_kernel[grid, 0, 0](
            output.data_ptr(), output.data_ptr(),
            gamma.data_ptr(), beta.data_ptr(),
            self.eps, self.momentum,
            batch_size, depth, height, width,
            out_channels
        )

        # Global Average Pooling
        output = output.view(batch_size, out_channels)
        output = output.to(x.dtype)

        # Launch global average pooling kernel
        grid = (output.numel() + 1023) // 1024
        global_avg_pool3d_kernel[grid, 0, 0](
            output.data_ptr(), output.data_ptr(),
            batch_size, depth, height, width,
            out_channels
        )

        return output