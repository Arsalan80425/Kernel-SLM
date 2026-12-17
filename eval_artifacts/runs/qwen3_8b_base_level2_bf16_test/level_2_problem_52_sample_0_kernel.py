import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for Conv2d with BF16 input and FP32 accumulation
@triton.jit
def conv2d_kernel(
    input_ptr, weight_ptr, output_ptr,
    input_shape, weight_shape, output_shape,
    stride_h, stride_w, padding_h, padding_w,
    num_channels, kernel_h, kernel_w,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    num_warps: tl.constexpr,
    num_stages: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    h = offset // (output_shape[2] * output_shape[3])
    w = (offset // output_shape[3]) % output_shape[2]
    c = (offset % output_shape[3]) % output_shape[1]
    o = offset % output_shape[3]

    # Compute the input coordinates
    h_in = h * stride_h - padding_h
    w_in = w * stride_w - padding_w
    c_in = c

    # Initialize accumulator
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    # Iterate over the kernel
    for kh in range(kernel_h):
        for kw in range(kernel_w):
            # Compute the input offset
            input_offset = (
                c_in + num_channels * (h_in + kh) * output_shape[3] + w_in + kw
            )
            input_val = tl.load(input_ptr + input_offset, mask=tl.arange(0, BLOCK_SIZE) < output_shape[3], other=0.0)
            weight_val = tl.load(weight_ptr + (kh * kernel_w + kw) * num_channels + c_in, other=0.0)
            acc += input_val * weight_val

    # Store the result
    tl.store(output_ptr + offset, acc)

# Triton kernel for BatchNorm2d with BF16 input and FP32 accumulation
@triton.jit
def batchnorm2d_kernel(
    input_ptr, output_ptr,
    mean_ptr, var_ptr,
    num_channels, height, width,
    eps: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    num_warps: tl.constexpr,
    num_stages: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    h = offset // (height * width)
    w = (offset // width) % height
    c = offset % width

    # Load input
    input_val = tl.load(input_ptr + offset, other=0.0)

    # Compute normalization
    mean = tl.load(mean_ptr + c, other=0.0)
    var = tl.load(var_ptr + c, other=0.0)
    inv_std = 1.0 / tl.sqrt(var + eps)

    # Apply batch norm
    output_val = (input_val - mean) * inv_std

    # Store the result
    tl.store(output_ptr + offset, output_val)

# Custom CUDA C++ kernel for Conv2d and BatchNorm2d
cpp_sources = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__global__ void conv2d_kernel(
    const half* input, const half* weight, half* output,
    int input_shape[4], int weight_shape[4], int output_shape[4],
    int stride_h, int stride_w, int padding_h, int padding_w,
    int num_channels, int kernel_h, int kernel_w,
    int block_size, int group_size, int num_warps, int num_stages
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int offset = pid * block_size + threadIdx.y;
    int h = offset / (output_shape[2] * output_shape[3]);
    int w = (offset / output_shape[3]) % output_shape[2];
    int c = (offset % output_shape[3]) % output_shape[1];
    int o = offset % output_shape[3];

    int h_in = h * stride_h - padding_h;
    int w_in = w * stride_w - padding_w;
    int c_in = c;

    float acc = 0.0f;

    for (int kh = 0; kh < kernel_h; ++kh) {
        for (int kw = 0; kw < kernel_w; ++kw) {
            int input_offset = c_in + num_channels * (h_in + kh) * output_shape[3] + w_in + kw;
            float input_val = __half2float(input[input_offset]);
            float weight_val = __half2float(weight[(kh * kernel_w + kw) * num_channels + c_in]);
            acc += input_val * weight_val;
        }
    }

    output[offset] = __float2half(acc);
}

__global__ void batchnorm2d_kernel(
    const half* input, half* output,
    const float* mean, const float* var,
    int num_channels, int height, int width,
    float eps,
    int block_size, int num_warps, int num_stages
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int offset = pid * block_size + threadIdx.y;
    int h = offset / (height * width);
    int w = (offset / width) % height;
    int c = offset % width;

    float input_val = __half2float(input[offset]);
    float mean_val = mean[c];
    float var_val = var[c];
    float inv_std = 1.0f / sqrtf(var_val + eps);

    output[offset] = __float2half((input_val - mean_val) * inv_std);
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

        # Initialize weights and biases
        self.weight = torch.nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size, dtype=torch.bfloat16))
        self.bias = torch.nn.Parameter(torch.randn(out_channels, dtype=torch.bfloat16))
        self.register_buffer('running_mean', torch.zeros(out_channels, dtype=torch.float32))
        self.register_buffer('running_var', torch.ones(out_channels, dtype=torch.float32))

    def forward(self, x):
        # Conv2d
        batch_size, in_channels, height, width = x.shape
        out_channels = self.out_channels
        kernel_h, kernel_w = self.kernel_size, self.kernel_size
        stride_h, stride_w = 1, 1
        padding_h, padding_w = (kernel_h - 1) // 2, (kernel_w - 1) // 2

        # Output shape
        out_h = (height + 2 * padding_h - kernel_h) // stride_h + 1
        out_w = (width + 2 * padding_w - kernel_w) // stride_w + 1
        output_shape = (batch_size, out_channels, out_h, out_w)

        # Allocate output
        output = torch.empty(output_shape, dtype=x.dtype, device=x.device)

        # Launch Conv2d kernel
        grid = (output_shape[0] * output_shape[1] * output_shape[2] * output_shape[3] + 255) // 256
        conv_kernel(
            input=x.contiguous().data_ptr(),
            weight=self.weight.contiguous().data_ptr(),
            output=output.contiguous().data_ptr(),
            input_shape=x.shape,
            weight_shape=self.weight.shape,
            output_shape=output.shape,
            stride_h=stride_h,
            stride_w=stride_w,
            padding_h=padding_h,
            padding_w=padding_w,
            num_channels=in_channels,
            kernel_h=kernel_h,
            kernel_w=kernel_w,
            block_size=256,
            group_size=1,
            num_warps=4,
            num_stages=2,
            grid=grid,
            block=(256, 1, 1)
        )

        # Apply activation: tanh(softplus(x)) * x
        # This is a custom operation, so we'll implement it in a separate kernel
        # For simplicity, we'll use PyTorch's operations here
        x = torch.nn.functional.softplus(output)
        x = torch.tanh(x)
        x = x * output

        # BatchNorm2d
        # Compute mean and variance
        mean = x.mean(dim=(0, 2, 3))
        var = x.var(dim=(0, 2, 3), unbiased=False)

        # Update running mean and variance
        self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mean
        self.running_var = (1 - self.momentum) * self.running_var + self.momentum * var

        # Normalize
        x = (x - mean.view(1, -1, 1, 1)) / torch.sqrt(self.running_var.view(1, -1, 1, 1) + self.eps)

        return x