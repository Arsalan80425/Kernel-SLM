import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for Conv2d with bias and activation
@triton.jit
def conv2d_kernel(
    input_ptr, weight_ptr, bias_ptr, output_ptr,
    input_channels, output_channels, kernel_size,
    stride, padding, batch_size, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off_out = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    out = tl.load(output_ptr + off_out, mask=off_out < batch_size * output_channels * height * width, other=0.0)
    
    # Compute the position in the input
    input_offset = 0
    for i in range(output_channels):
        for j in range(height):
            for k in range(width):
                input_offset = i * height * width + j * width + k
                input_val = tl.load(input_ptr + input_offset, other=0.0)
                # Apply weight and bias
                weight_val = tl.load(weight_ptr + i * input_channels * kernel_size * kernel_size + input_offset, other=0.0)
                out[i * height * width + j * width + k] += input_val * weight_val
    # Apply bias
    for i in range(output_channels):
        bias_val = tl.load(bias_ptr + i, other=0.0)
        for j in range(height):
            for k in range(width):
                out[i * height * width + j * width + k] += bias_val
    # Apply activation
    for i in range(output_channels):
        for j in range(height):
            for k in range(width):
                out[i * height * width + j * width + k] = tl.tanh(tl.softplus(out[i * height * width + j * width + k]))
    # Store output
    tl.store(output_ptr + off_out, out)

# Triton kernel for BatchNorm2d
@triton.jit
def batchnorm2d_kernel(
    input_ptr, output_ptr, mean_ptr, var_ptr,
    input_channels, batch_size, height, width,
    eps, momentum,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off_out = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    out = tl.load(output_ptr + off_out, mask=off_out < batch_size * input_channels * height * width, other=0.0)
    
    # Compute mean and variance
    mean = 0.0
    var = 0.0
    for i in range(input_channels):
        for j in range(height):
            for k in range(width):
                val = tl.load(input_ptr + i * height * width + j * width + k, other=0.0)
                mean += val
                var += val * val
    mean /= batch_size * input_channels * height * width
    var /= batch_size * input_channels * height * width
    tl.store(mean_ptr, mean)
    tl.store(var_ptr, var)
    
    # Apply batch normalization
    for i in range(input_channels):
        for j in range(height):
            for k in range(width):
                val = tl.load(input_ptr + i * height * width + j * width + k, other=0.0)
                out[i * height * width + j * width + k] = (val - mean) / tl.sqrt(var + eps)
    # Store output
    tl.store(output_ptr + off_out, out)

# Custom CUDA C++ kernel for Conv2d with bias and activation
cpp_sources = """
#include <cuda_runtime.h>
#include <math_constants.h>

__global__ void conv2d_kernel(
    const float* input, const float* weight, const float* bias, float* output,
    int input_channels, int output_channels, int kernel_size,
    int stride, int padding, int batch_size, int height, int width
) {
    int batch = blockIdx.x;
    int out_h = blockIdx.y;
    int out_w = blockIdx.z;
    int out_c = threadIdx.x;
    int in_c = threadIdx.y;
    int in_h = threadIdx.z;
    int in_w = threadIdx.w;

    int offset = batch * output_channels * height * width + out_c * height * width + out_h * width + out_w;
    float val = 0.0f;

    for (int i = 0; i < kernel_size; ++i) {
        for (int j = 0; j < kernel_size; ++j) {
            int in_batch = batch;
            int in_h_idx = out_h + i - kernel_size / 2;
            int in_w_idx = out_w + j - kernel_size / 2;
            if (in_h_idx >= 0 && in_h_idx < height && in_w_idx >= 0 && in_w_idx < width) {
                int in_offset = in_batch * input_channels * height * width + in_c * height * width + in_h_idx * width + in_w_idx;
                val += input[in_offset] * weight[out_c * input_channels * kernel_size * kernel_size + in_c * kernel_size * kernel_size + i * kernel_size + j];
            }
        }
    }

    val += bias[out_c];
    val = tanh(softplus(val));
    output[offset] = val;
}
"""

# Custom CUDA C++ kernel for BatchNorm2d
cpp_sources += """
__global__ void batchnorm2d_kernel(
    const float* input, float* output,
    float* mean, float* var,
    int input_channels, int batch_size, int height, int width,
    float eps, float momentum
) {
    int batch = blockIdx.x;
    int in_c = threadIdx.x;
    int in_h = threadIdx.y;
    int in_w = threadIdx.z;

    float val = 0.0f;
    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int i = 0; i < batch_size; ++i) {
        int in_offset = i * input_channels * height * width + in_c * height * width + in_h * width + in_w;
        val = input[in_offset];
        sum += val;
        sum_sq += val * val;
    }

    float mean_val = sum / (batch_size * input_channels * height * width);
    float var_val = sum_sq / (batch_size * input_channels * height * width) - mean_val * mean_val;
    var_val = max(var_val, eps);

    tl::store(mean, mean_val);
    tl::store(var, var_val);

    for (int i = 0; i < batch_size; ++i) {
        int in_offset = i * input_channels * height * width + in_c * height * width + in_h * width + in_w;
        val = input[in_offset];
        output[in_offset] = (val - mean_val) / sqrt(var_val);
    }
}
"""

# Load the CUDA C++ kernels
conv_kernel = load_inline(
    name="conv2d_kernel",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["conv2d_kernel"],
    verbose=False
)

batchnorm_kernel = load_inline(
    name="batchnorm2d_kernel",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["batchnorm2d_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, eps=1e-5, momentum=0.1):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.eps = eps
        self.momentum = momentum
        self.weight = torch.nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size))
        self.bias = torch.nn.Parameter(torch.randn(out_channels))
        self.register_buffer('running_mean', torch.zeros(out_channels))
        self.register_buffer('running_var', torch.ones(out_channels))

    def forward(self, x):
        # Conv2d with bias and activation
        batch_size, in_channels, height, width = x.shape
        output = torch.empty_like(x)
        grid = (batch_size, 1, 1)
        conv_kernel(
            input=x, weight=self.weight, bias=self.bias, output=output,
            input_channels=in_channels, output_channels=self.out_channels, kernel_size=self.kernel_size,
            stride=1, padding=1, batch_size=batch_size, height=height, width=width,
            grid=grid
        )
        
        # BatchNorm2d
        output = output.contiguous()
        grid = (self.out_channels, 1, 1)
        batchnorm_kernel(
            input=output, output=output,
            mean=self.running_mean, var=self.running_var,
            input_channels=self.out_channels, batch_size=batch_size, height=height, width=width,
            eps=self.eps, momentum=self.momentum,
            grid=grid
        )
        return output