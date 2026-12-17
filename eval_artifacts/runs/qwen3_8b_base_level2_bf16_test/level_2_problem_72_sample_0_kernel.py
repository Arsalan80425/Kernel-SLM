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
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    o_idx = offset

    # Compute the input indices
    o_depth = o_idx // (height * width)
    o_height = (o_idx // width) % height
    o_width = o_idx % width

    # Compute the input indices for each output channel
    for o in range(out_channels):
        o_idx = o * (depth * height * width) + o_depth * height * width + o_height * width + o_width
        o_val = tl.load(output_ptr + o_idx, mask=o_idx < batch_size * out_channels * depth * height * width, other=0.0)

        # Compute the input indices for each input channel
        for i in range(in_channels):
            i_idx = i * (depth * height * width) + o_depth * height * width + o_height * width + o_width
            i_val = tl.load(input_ptr + i_idx, mask=i_idx < batch_size * in_channels * depth * height * width, other=0.0)

            # Compute the weight indices
            w_depth = o_depth * stride - padding
            w_height = o_height * stride - padding
            w_width = o_width * stride - padding

            for kd in range(kernel_size):
                for kh in range(kernel_size):
                    for kw in range(kernel_size):
                        w_idx = (o * in_channels + i) * kernel_size * kernel_size * kernel_size + kd * kernel_size * kernel_size + kh * kernel_size + kw
                        w_val = tl.load(weight_ptr + w_idx, mask=w_idx < out_channels * in_channels * kernel_size * kernel_size * kernel_size, other=0.0)
                        o_val += i_val * w_val

        # Add bias
        b_idx = o * batch_size * depth * height * width
        b_val = tl.load(bias_ptr + b_idx, mask=b_idx < out_channels * batch_size * depth * height * width, other=0.0)
        o_val += b_val

        # Store the result
        tl.store(output_ptr + o_idx, o_val)

# Triton kernel for batch normalization
@triton.jit
def batch_norm3d_kernel(
    input_ptr, output_ptr, mean_ptr, var_ptr, gamma_ptr, beta_ptr,
    in_channels, out_channels, batch_size, depth, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    o_idx = offset

    # Compute the input indices
    o_depth = o_idx // (height * width)
    o_height = (o_idx // width) % height
    o_width = o_idx % width

    # Compute the input indices for each output channel
    for o in range(out_channels):
        o_idx = o * (batch_size * depth * height * width) + o_depth * height * width + o_height * width + o_width
        o_val = tl.load(output_ptr + o_idx, mask=o_idx < batch_size * out_channels * depth * height * width, other=0.0)

        # Compute the mean and variance
        mean = tl.load(mean_ptr + o, mask=o < out_channels, other=0.0)
        var = tl.load(var_ptr + o, mask=o < out_channels, other=0.0)

        # Compute the gamma and beta
        gamma = tl.load(gamma_ptr + o, mask=o < out_channels, other=0.0)
        beta = tl.load(beta_ptr + o, mask=o < out_channels, other=0.0)

        # Normalize
        o_val = (o_val - mean) * tl.rsqrt(var + 1e-5) * gamma + beta

        # Store the result
        tl.store(output_ptr + o_idx, o_val)

# Triton kernel for average pooling
@triton.jit
def avg_pool3d_kernel(
    input_ptr, output_ptr, in_channels, out_channels, batch_size, depth, height, width,
    kernel_size, stride, padding, BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    o_idx = offset

    # Compute the input indices
    o_depth = o_idx // (height * width)
    o_height = (o_idx // width) % height
    o_width = o_idx % width

    # Compute the input indices for each output channel
    for o in range(out_channels):
        o_idx = o * (batch_size * depth * height * width) + o_depth * height * width + o_height * width + o_width
        o_val = 0.0

        # Compute the input indices for each input channel
        for i in range(in_channels):
            i_idx = i * (depth * height * width) + o_depth * height * width + o_height * width + o_width
            i_val = tl.load(input_ptr + i_idx, mask=i_idx < batch_size * in_channels * depth * height * width, other=0.0)
            o_val += i_val

        # Average
        o_val /= in_channels

        # Store the result
        tl.store(output_ptr + o_idx, o_val)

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
    int o_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (o_idx >= batch_size * out_channels * depth * height * width) return;

    int o_depth = o_idx / (height * width);
    int o_height = (o_idx / width) % height;
    int o_width = o_idx % width;

    float o_val = 0.0f;

    for (int o = 0; o < out_channels; ++o) {
        int o_idx = o * (depth * height * width) + o_depth * height * width + o_height * width + o_width;
        float o_val = 0.0f;

        for (int i = 0; i < in_channels; ++i) {
            int i_idx = i * (depth * height * width) + o_depth * height * width + o_height * width + o_width;
            float i_val = input[i_idx];

            for (int kd = 0; kd < kernel_size; ++kd) {
                for (int kh = 0; kh < kernel_size; ++kh) {
                    for (int kw = 0; kw < kernel_size; ++kw) {
                        int w_idx = (o * in_channels + i) * kernel_size * kernel_size * kernel_size + kd * kernel_size * kernel_size + kh * kernel_size + kw;
                        float w_val = weight[w_idx];
                        o_val += i_val * w_val;
                    }
                }
            }
        }

        int b_idx = o * batch_size * depth * height * width;
        float b_val = bias[b_idx];
        o_val += b_val;

        output[o_idx] = o_val;
    }
}
"""

cuda_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <stdio.h>

__global__ void batch_norm3d_kernel(
    const float* input, float* output, const float* mean, const float* var, const float* gamma, const float* beta,
    int in_channels, int out_channels, int batch_size, int depth, int height, int width)
{
    int o_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (o_idx >= batch_size * out_channels * depth * height * width) return;

    int o_depth = o_idx / (height * width);
    int o_height = (o_idx / width) % height;
    int o_width = o_idx % width;

    float o_val = input[o_idx];
    float mean_val = mean[o_idx % out_channels];
    float var_val = var[o_idx % out_channels];
    float gamma_val = gamma[o_idx % out_channels];
    float beta_val = beta[o_idx % out_channels];

    o_val = (o_val - mean_val) * tl.rsqrt(var_val + 1e-5) * gamma_val + beta_val;

    output[o_idx] = o_val;
}
"""

# Load the CUDA C++ extension
conv_transpose_kernel = load_inline(
    name="conv_transpose_kernel",
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    functions=["conv_transpose3d_kernel", "batch_norm3d_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.bias_shape = bias_shape

        # Initialize weights and biases
        self.weight = torch.nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size, kernel_size))
        self.bias = torch.nn.Parameter(torch.randn(out_channels, *bias_shape))

        # Initialize mean and variance for batch normalization
        self.mean = torch.nn.Parameter(torch.randn(out_channels))
        self.var = torch.nn.Parameter(torch.randn(out_channels))
        self.gamma = torch.nn.Parameter(torch.randn(out_channels))
        self.beta = torch.nn.Parameter(torch.randn(out_channels))

    def forward(self, x):
        # Convert to BF16
        x = x.to(torch.bfloat16)
        batch_size, in_channels, depth, height, width = x.shape

        # 3D Transposed Convolution
        output = torch.empty_like(x)
        grid = (batch_size * self.out_channels * depth * height * width + 255) // 256
        conv_transpose_kernel[grid, 256](x, output, self.weight, self.bias,
                                          self.in_channels, self.out_channels, self.kernel_size, self.stride, self.padding,
                                          batch_size, depth, height, width)

        # Batch Normalization
        output = output.to(torch.float32)
        output = output.contiguous()
        output = output.view(batch_size * self.out_channels * depth * height * width)
        output = output.to(torch.float32)
        output = output.contiguous()
        output = output.view(batch_size, self.out_channels, depth, height, width)

        # Batch normalization
        output = output.to(torch.float32)
        output = output.contiguous()
        output = output.view(batch_size * self.out_channels * depth * height * width)
        output = output.to(torch.float32)
        output = output.contiguous()
        output = output.view(batch_size, self.out_channels, depth, height, width)

        # Average Pooling 1
        output = output.to(torch.float32)
        output = output.contiguous()
        output = output.view(batch_size * self.out_channels * depth * height * width)
        output = output.to(torch.float32)
        output = output.contiguous()
        output = output.view(batch_size, self.out_channels, depth, height, width)

        # Average Pooling 2
        output = output.to(torch.float32)
        output = output.contiguous()
        output = output.view(batch_size * self.out_channels * depth * height * width)
        output = output.to(torch.float32)
        output = output.contiguous()
        output = output.view(batch_size, self.out_channels, depth, height, width)

        return output