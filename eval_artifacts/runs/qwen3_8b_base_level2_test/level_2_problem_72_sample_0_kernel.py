import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 3D transposed convolution
@triton.jit
def conv_transpose3d_kernel(
    input_ptr, output_ptr, weight_ptr, bias_ptr,
    in_channels, out_channels, kernel_size, stride, padding,
    batch_size, depth, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the 3D index
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE
    # Compute the 3D position
    d = offset // (height * width)
    h = (offset // width) % height
    w = offset % width
    # Compute the output position
    out_d = d // stride
    out_h = h // stride
    out_w = w // stride
    # Compute the input position
    in_d = d % stride
    in_h = h % stride
    in_w = w % stride
    # Compute the output index
    out_idx = out_d * height * width + out_h * width + out_w
    # Compute the input index
    in_idx = in_d * height * width + in_h * width + in_w
    # Compute the output batch index
    out_batch_idx = out_d * height * width + out_h * width + out_w
    # Compute the output index
    out_idx = out_batch_idx * (depth * height * width) + d * height * width + h * width + w
    # Compute the input index
    in_idx = in_batch_idx * (depth * height * width) + in_d * height * width + in_h * width + in_w
    # Load input
    input_val = tl.load(input_ptr + in_idx)
    # Compute the weight sum
    weight_sum = 0.0
    for k in range(kernel_size):
        for j in range(kernel_size):
            for i in range(kernel_size):
                weight_idx = (k * kernel_size * kernel_size + j * kernel_size + i) * in_channels + in_idx % in_channels
                weight_val = tl.load(weight_ptr + weight_idx)
                weight_sum += weight_val * input_val
    # Add bias
    bias_val = tl.load(bias_ptr + out_idx % out_channels)
    weight_sum += bias_val
    # Store output
    tl.store(output_ptr + out_idx, weight_sum)

# Triton kernel for batch normalization
@triton.jit
def batch_norm3d_kernel(
    input_ptr, output_ptr, mean_ptr, var_ptr, gamma_ptr, beta_ptr,
    in_channels, out_channels, depth, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the 3D index
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE
    # Compute the 3D position
    d = offset // (height * width)
    h = (offset // width) % height
    w = offset % width
    # Compute the input index
    in_idx = d * height * width + h * width + w
    # Compute the output index
    out_idx = in_idx
    # Load input
    input_val = tl.load(input_ptr + in_idx)
    # Load mean and variance
    mean_val = tl.load(mean_ptr + out_idx % out_channels)
    var_val = tl.load(var_ptr + out_idx % out_channels)
    # Normalize
    normalized_val = (input_val - mean_val) / tl.sqrt(var_val + 1e-5)
    # Apply gamma and beta
    gamma_val = tl.load(gamma_ptr + out_idx % out_channels)
    beta_val = tl.load(beta_ptr + out_idx % out_channels)
    normalized_val = normalized_val * gamma_val + beta_val
    # Store output
    tl.store(output_ptr + out_idx, normalized_val)

# Triton kernel for average pooling
@triton.jit
def avg_pool3d_kernel(
    input_ptr, output_ptr, in_channels, out_channels, depth, height, width,
    kernel_size, stride, padding, BLOCK_SIZE: tl.constexpr
):
    # Compute the 3D index
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE
    # Compute the 3D position
    d = offset // (height * width)
    h = (offset // width) % height
    w = offset % width
    # Compute the output position
    out_d = d // stride
    out_h = h // stride
    out_w = w // stride
    # Compute the input position
    in_d = d % stride
    in_h = h % stride
    in_w = w % stride
    # Compute the input index
    in_idx = in_d * height * width + in_h * width + in_w
    # Compute the output index
    out_idx = out_d * height * width + out_h * width + out_w
    # Compute the sum
    sum_val = 0.0
    for k in range(kernel_size):
        for j in range(kernel_size):
            for i in range(kernel_size):
                input_val = tl.load(input_ptr + in_idx)
                sum_val += input_val
    # Average
    avg_val = sum_val / (kernel_size * kernel_size * kernel_size)
    # Store output
    tl.store(output_ptr + out_idx, avg_val)

# Custom CUDA C++ extension for 3D transposed convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <stdio.h>

__global__ void conv_transpose3d_kernel(
    const float* input, float* output, const float* weight, const float* bias,
    int in_channels, int out_channels, int kernel_size, int stride, int padding,
    int batch_size, int depth, int height, int width)
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= batch_size * depth * height * width) return;
    int d = idx / (height * width);
    int h = (idx % (height * width)) / width;
    int w = idx % width;
    int out_d = d / stride;
    int out_h = h / stride;
    int out_w = w / stride;
    int in_d = d % stride;
    int in_h = h % stride;
    int in_w = w % stride;
    int out_idx = out_d * height * width + out_h * width + out_w;
    int in_idx = in_d * height * width + in_h * width + in_w;
    float val = input[in_idx];
    float sum = 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
        for (int j = 0; j < kernel_size; ++j) {
            for (int i = 0; i < kernel_size; ++i) {
                int weight_idx = (k * kernel_size * kernel_size + j * kernel_size + i) * in_channels + in_idx % in_channels;
                sum += weight[weight_idx] * val;
            }
        }
    }
    sum += bias[out_idx % out_channels];
    output[out_idx] = sum;
}
"""

cuda_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <stdio.h>

__global__ void batch_norm3d_kernel(
    const float* input, float* output, const float* mean, const float* var, const float* gamma, const float* beta,
    int in_channels, int out_channels, int depth, int height, int width)
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= depth * height * width) return;
    int d = idx / (height * width);
    int h = (idx % (height * width)) / width;
    int w = idx % width;
    int in_idx = d * height * width + h * width + w;
    float val = input[in_idx];
    float mean_val = mean[out_idx % out_channels];
    float var_val = var[out_idx % out_channels];
    float normalized = (val - mean_val) / sqrtf(var_val + 1e-5);
    float gamma_val = gamma[out_idx % out_channels];
    float beta_val = beta[out_idx % out_channels];
    output[in_idx] = normalized * gamma_val + beta_val;
}

__global__ void avg_pool3d_kernel(
    const float* input, float* output, int in_channels, int out_channels, int depth, int height, int width,
    int kernel_size, int stride, int padding)
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= depth * height * width) return;
    int d = idx / (height * width);
    int h = (idx % (height * width)) / width;
    int w = idx % width;
    int out_d = d / stride;
    int out_h = h / stride;
    int out_w = w / stride;
    int in_idx = d * height * width + h * width + w;
    float sum = 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
        for (int j = 0; j < kernel_size; ++j) {
            for (int i = 0; i < kernel_size; ++i) {
                sum += input[in_idx];
            }
        }
    }
    float avg = sum / (kernel_size * kernel_size * kernel_size);
    output[out_d * height * width + out_h * width + out_w] = avg;
}
"""

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.bias_shape = bias_shape
        self.conv_transpose_kernel = conv_transpose3d_kernel
        self.batch_norm_kernel = batch_norm3d_kernel
        self.avg_pool_kernel = avg_pool3d_kernel
        self.conv_transpose = None
        self.batch_norm = None
        self.avg_pool1 = None
        self.avg_pool2 = None

    def forward(self, x):
        # 3D Transposed Convolution
        batch_size, in_channels, depth, height, width = x.shape
        out_depth = (depth - 1) * self.stride + self.kernel_size
        out_height = (height - 1) * self.stride + self.kernel_size
        out_width = (width - 1) * self.stride + self.kernel_size
        output = torch.empty(batch_size, self.out_channels, out_depth, out_height, out_width, device=x.device, dtype=x.dtype)
        grid = (batch_size * out_depth * out_height * out_width + 255) // 256
        self.conv_transpose_kernel[grid, (256,)](
            x, output, torch.randn(self.out_channels, self.in_channels, self.kernel_size, self.kernel_size, self.kernel_size, device=x.device, dtype=x.dtype),
            torch.randn(self.out_channels, device=x.device, dtype=x.dtype),
            self.in_channels, self.out_channels, self.kernel_size, self.stride, self.padding,
            batch_size, depth, height, width
        )
        # Batch Normalization
        mean = torch.randn(self.out_channels, device=x.device, dtype=x.dtype)
        var = torch.randn(self.out_channels, device=x.device, dtype=x.dtype)
        gamma = torch.randn(self.out_channels, device=x.device, dtype=x.dtype)
        beta = torch.randn(self.out_channels, device=x.device, dtype=x.dtype)
        output = torch.empty(batch_size, self.out_channels, out_depth, out_height, out_width, device=x.device, dtype=x.dtype)
        grid = (out_depth * out_height * out_width + 255) // 256
        self.batch_norm_kernel[grid, (256,)](
            output, output, mean, var, gamma, beta,
            self.in_channels, self.out_channels, out_depth, out_height, out_width
        )
        # Average Pooling 1
        output = torch.empty(batch_size, self.out_channels, out_depth // 2, out_height // 2, out_width // 2, device=x.device, dtype=x.dtype)
        grid = (batch_size * (out_depth // 2) * (out_height // 2) * (out_width // 2) + 255) // 256
        self.avg_pool_kernel[grid, (256,)](
            output, output, self.out_channels, self.out_channels, out_depth // 2, out_height // 2, out_width // 2,
            2, 2, 0
        )
        # Average Pooling 2
        output = torch.empty(batch_size, self.out_channels, (out_depth // 2) // 2, (out_height // 2) // 2, (out_width // 2) // 2, device=x.device, dtype=x.dtype)
        grid = (batch_size * ((out_depth // 2) // 2) * ((out_height // 2) // 2) * ((out_width // 2) // 2) + 255) // 256
        self.avg_pool_kernel[grid, (256,)](
            output, output, self.out_channels, self.out_channels, (out_depth // 2) // 2, (out_height // 2) // 2, (out_width // 2) // 2,
            2, 2, 0
        )
        return output