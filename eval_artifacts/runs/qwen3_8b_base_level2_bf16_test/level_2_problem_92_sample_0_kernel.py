```python
import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for convolution
@triton.jit
def conv_kernel(
    input_ptr, output_ptr, weight_ptr, bias_ptr,
    input_channels, output_channels, kernel_size,
    stride, padding, batch_size, height, width,
    num_threads: tl.constexpr, BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    num_blocks = (batch_size * output_channels * (height + 2 * padding) * (width + 2 * padding)) // num_threads
    if pid >= num_blocks:
        return

    # Compute the output index
    out_idx = pid * num_threads + tl.arange(0, num_threads)
    out_idx = tl.reshape(out_idx, (batch_size, output_channels, height + 2 * padding, width + 2 * padding, num_threads))
    out_idx = tl.reshape(out_idx, (-1, num_threads))

    # Compute the input index
    input_idx = tl.reshape(out_idx, (-1, num_threads))
    input_idx = tl.reshape(input_idx, (batch_size, output_channels, height + 2 * padding, width + 2 * padding, num_threads))
    input_idx = tl.reshape(input_idx, (-1, num_threads))

    # Compute the input offset
    input_offset = input_idx * input_channels
    input_offset = tl.reshape(input_offset, (-1, num_threads))

    # Load weights
    weight = tl.load(weight_ptr + tl.arange(0, num_threads), None, 0)
    weight = tl.reshape(weight, (num_threads,))

    # Compute the output
    output = tl.zeros((num_threads,), dtype=tl.float32)
    for i in range(kernel_size):
        for j in range(kernel_size):
            input_offset = input_idx + i * (width + 2 * padding) + j
            input_offset = tl.reshape(input_offset, (-1, num_threads))
            input_offset = tl.reshape(input_offset, (-1, num_threads))
            input_val = tl.load(input_ptr + input_offset, None, 0)
            output += input_val * weight

    # Apply bias
    if bias_ptr is not None:
        bias = tl.load(bias_ptr + tl.arange(0, num_threads), None, 0)
        output += bias

    # Store output
    tl.store(output_ptr + out_idx, output)

# Triton kernel for group normalization
@triton.jit
def group_norm_kernel(
    input_ptr, output_ptr, gamma_ptr, beta_ptr,
    input_channels, output_channels, groups,
    eps, batch_size, height, width,
    num_threads: tl.constexpr, BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    num_blocks = (batch_size * groups * height * width) // num_threads
    if pid >= num_blocks:
        return

    # Compute the output index
    out_idx = pid * num_threads + tl.arange(0, num_threads)
    out_idx = tl.reshape(out_idx, (batch_size, groups, height, width, num_threads))
    out_idx = tl.reshape(out_idx, (-1, num_threads))

    # Compute the input index
    input_idx = tl.reshape(out_idx, (-1, num_threads))
    input_idx = tl.reshape(input_idx, (batch_size, groups, height, width, num_threads))
    input_idx = tl.reshape(input_idx, (-1, num_threads))

    # Load input
    input_val = tl.load(input_ptr + input_idx, None, 0)
    input_val = tl.reshape(input_val, (num_threads,))

    # Compute mean and variance
    mean = tl.mean(input_val)
    var = tl.var(input_val, mean)

    # Normalize
    input_val = (input_val - mean) / tl.sqrt(var + eps)

    # Apply gamma and beta
    if gamma_ptr is not None:
        gamma = tl.load(gamma_ptr + tl.arange(0, num_threads), None, 0)
        input_val *= gamma
    if beta_ptr is not None:
        beta = tl.load(beta_ptr + tl.arange(0, num_threads), None, 0)
        input_val += beta

    # Store output
    tl.store(output_ptr + out_idx, input_val)

# Triton kernel for tanh
@triton.jit
def tanh_kernel(
    input_ptr, output_ptr,
    input_channels, output_channels, batch_size, height, width,
    num_threads: tl.constexpr, BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    num_blocks = (batch_size * output_channels * height * width) // num_threads
    if pid >= num_blocks:
        return

    # Compute the output index
    out_idx = pid * num_threads + tl.arange(0, num_threads)
    out_idx = tl.reshape(out_idx, (batch_size, output_channels, height, width, num_threads))
    out_idx = tl.reshape(out_idx, (-1, num_threads))

    # Compute the input index
    input_idx = tl.reshape(out_idx, (-1, num_threads))
    input_idx = tl.reshape(input_idx, (batch_size, output_channels, height, width, num_threads))
    input_idx = tl.reshape(input_idx, (-1, num_threads))

    # Load input
    input_val = tl.load(input_ptr + input_idx, None, 0)
    input_val = tl.reshape(input_val, (num_threads,))

    # Compute tanh
    output_val = input_val * (2.0 / (1.0 + tl.exp(-2.0 * input_val)) - 1.0)

    # Store output
    tl.store(output_ptr + out_idx, output_val)

# Triton kernel for hard_swish
@triton.jit
def hard_swish_kernel(
    input_ptr, output_ptr,
    input_channels, output_channels, batch_size, height, width,
    num_threads: tl.constexpr, BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    num_blocks = (batch_size * output_channels * height * width) // num_threads
    if pid >= num_blocks:
        return

    # Compute the output index
    out_idx = pid * num_threads + tl.arange(0, num_threads)
    out_idx = tl.reshape(out_idx, (batch_size, output_channels, height, width, num_threads))
    out_idx = tl.reshape(out_idx, (-1, num_threads))

    # Compute the input index
    input_idx = tl.reshape(out_idx, (-1, num_threads))
    input_idx = tl.reshape(input_idx, (batch_size, output_channels, height, width, num_threads))
    input_idx = tl.reshape(input_idx, (-1, num_threads))

    # Load input
    input_val = tl.load(input_ptr + input_idx, None, 0)
    input_val = tl.reshape(input_val, (num_threads,))

    # Compute hard_swish
    output_val = input_val * (input_val + 3.0) / 6.0

    # Store output
    tl.store(output_ptr + out_idx, output_val)

# Triton kernel for logsumexp
@triton.jit
def logsumexp_kernel(
    input_ptr, output_ptr,
    input_channels, output_channels, batch_size, height, width,
    num_threads: tl.constexpr, BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    num_blocks = (batch_size * output_channels * height * width) // num_threads
    if pid >= num_blocks:
        return

    # Compute the output index
    out_idx = pid * num_threads + tl.arange(0, num_threads)
    out_idx = tl.reshape(out_idx, (batch_size, output_channels, height, width, num_threads))
    out_idx = tl.reshape(out_idx, (-1, num_threads))

    # Compute the input index
    input_idx = tl.reshape(out_idx, (-1, num_threads))
    input_idx = tl.reshape(input_idx, (batch_size, output_channels, height, width, num_threads))
    input_idx = tl.reshape(input_idx, (-1, num_threads))

    # Load input
    input_val = tl.load(input_ptr + input_idx, None, 0)
    input_val = tl.reshape(input_val, (num_threads,))

    # Compute logsumexp
    max_val = tl.max(input_val)
    exp_val = tl.exp(input_val - max_val)
    sum_val = tl.sum(exp_val)
    output_val = max_val + tl.log(sum_val)

    # Store output
    tl.store(output_ptr + out_idx, output_val)

# Custom CUDA C++ kernel for convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void conv_kernel(
    const half* input, half* output, const half* weight, const half* bias,
    int input_channels, int output_channels, int kernel_size,
    int stride, int padding, int batch_size, int height, int width,
    int num_threads
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= num_threads) return;

    int batch = idx / (output_channels * (height + 2 * padding) * (width + 2 * padding));
    int channel = (idx / ((height + 2 * padding) * (width + 2 * padding))) % output_channels;
    int h = (idx / (width + 2 * padding)) % (height + 2 * padding);
    int w = idx % (width + 2 * padding);

    float sum = 0.0f;
    for (int i = 0; i < kernel_size; ++i) {
        for (int j = 0; j < kernel_size; ++j) {
            int input_h = h - padding + i;
            int input_w = w - padding + j;
            if (input_h >= 0 && input_h < height && input_w >= 0 && input_w < width) {
                int input_idx = batch * input_channels * height * width + channel * height * width + input_h * width + input_w;
                sum += __half2float(input[input_idx]) * __half2float(weight[channel * kernel_size * kernel_size + i * kernel_size + j]);
            }
        }
    }

    if (bias) {
        sum += __half2float(bias[channel]);
    }

    output[idx] = __float2half(sum);
}
"""

# Load the CUDA C++ kernel
conv_kernel_cuda = load_inline(
    name="conv_kernel",
    cpp_sources=cpp_sources,
    cuda_sources=[],
    functions=["conv_kernel"],
    verbose=False
)

# Custom CUDA C++ kernel for group normalization
cpp_sources_group_norm = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void group_norm_kernel(
    const half* input, half* output, const half* gamma, const half* beta,
    int input_channels, int output_channels, int groups,
    float eps, int batch_size, int height, int width,
    int num_threads
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= num_threads) return;

    int batch = idx / (groups * height * width);
    int group = (idx / (height * width)) % groups;
    int h = (idx / width) % height;
    int w = idx % width;

    float input_val = __half2float(input[idx]);
    float mean = 0.0f;
    float var = 0.0f;

    for (int i = 0; i < batch_size; ++i) {
        for (int j = 0; j < height; ++j) {
            for (int k = 0; k < width; ++k) {
                int input_idx = i * input_channels * height * width + group * height * width + j * width + k;
                input_val = __half2float(input[input_idx]);
                mean += input_val;
                var += input_val * input_val;
            }
        }
    }

    mean /= (batch_size * height * width);
    var /= (batch_size * height * width);
    var -= mean * mean;
    var = std::max(var, (float)1e-5);

    float norm_val = (input_val - mean) / std::sqrt(var + eps);
    if (gamma) {
        norm_val *= __half2float(gamma[group]);
    }
    if (beta) {
        norm_val += __half2float(beta[group]);
    }

    output[idx] = __float2half(norm_val);
}
"""

# Load the CUDA C++ kernel
group_norm_kernel_cuda = load_inline(
    name="group_norm_kernel",
    cpp_sources=cpp_sources_group_norm,
    cuda_sources=[],
    functions=["group_norm_kernel"],
    verbose=False
)

# Custom CUDA C++ kernel for tanh
cpp_sources_tanh = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void tanh_kernel(
    const half* input, half* output,
    int input_channels, int output_channels, int batch_size, int height, int width,
    int num_threads
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= num_threads) return;

    float input_val = __half2float(input[idx]);
    float output_val = input_val * (2.0f / (1.0f + __expf(-2.0f * input_val)) - 1.0f);

    output[idx] = __float2half(output_val);
}
"""

# Load the CUDA C++ kernel
tanh_kernel_cuda = load_inline(
    name="tanh_kernel",
    cpp_sources=cpp_sources_tanh,
    cuda_sources=[],
    functions=["tanh_kernel"],
    verbose=False
)

# Custom CUDA C++ kernel for hard_swish
cpp_sources_hard_swish = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void hard_swish_kernel(
    const half* input, half* output,
    int input_channels, int output_channels, int batch_size, int height, int width,
    int num_threads
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= num_threads) return;

    float input_val = __half2float(input[idx]);
    float output_val = input_val * (input_val + 3.0f) / 6.0f;

    output[idx] = __float2half(output_val);
}
"""

# Load the CUDA C++ kernel
hard_swish_kernel_cuda = load_inline(
    name="hard_swish_kernel",
    cpp_sources=cpp_sources_hard_swish,
    cuda_sources=[],
    functions=["hard_swish_kernel"],
    verbose=False
)

# Custom CUDA C++ kernel for logsumexp
cpp_sources_logsumexp = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void logsumexp_kernel(
    const half* input, half* output,
    int input_channels, int output_channels, int batch_size, int height, int width,
    int num_threads
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= num_threads) return;

    float input_val = __half2float(input[idx]);
    float max_val = input_val;
    float sum_exp = 0.0f;

    for (int i = 0; i < batch_size; ++i) {
        for (int j = 0; j < height; ++j) {
            for (int k = 0; k < width; ++k) {
                int input_idx = i * input_channels * height * width + idx;
                input_val = __half2float(input[input_idx]);
                max_val = std::max(max_val, input_val);
                sum_exp += std::exp(input_val - max_val);
            }
        }
    }

    float log_sum_exp = max_val + std::log(sum_exp);
    output[idx] = __float2half(log_sum_exp);
}
"""

# Load the CUDA C++ kernel
logsumexp_kernel_cuda = load_inline(
    name="logsumexp_kernel",
    cpp_sources=cpp_sources_logsumexp,
    cuda_sources=[],
    functions=["logsumexp_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, groups, eps=1e-5):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.groups = groups
        self.eps = eps

    def forward(self, x):
        # Convolution
        batch_size, input_channels, height, width = x.shape
        output_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = 1
        padding = (kernel_size - 1) // 2

        # Allocate output
        output_conv = torch.empty_like(x)

        # Launch convolution kernel
        num_threads = batch_size * output_channels * (height + 2 * padding) * (width + 2 * padding)
        grid = (num_threads + 255) // 256
        conv_kernel_cuda(
            input=x, output=output_conv, weight=None, bias=None,
            input_channels=input_channels, output_channels=output_channels, kernel_size=kernel_size,
            stride=stride, padding=padding, batch_size=batch_size, height=height, width=width,
            num_threads=num_threads,
            grid=grid, block=(256, 1, 1)
        )

        # Group Normalization
        output_norm = torch.empty_like(output_conv)
        num_threads = batch_size * self.groups * height * width
        grid = (num_threads + 255) // 256
        group_norm_kernel_cuda(
            input=output_conv, output=output_norm, gamma=None, beta=None,
            input_channels=input_channels, output_channels=output_channels, groups=self.groups,
            eps=self.eps, batch_size=batch_size, height=height, width=width,
            num_threads=num_threads,
            grid=grid, block=(256, 1, 1)
        )

        # Tanh
        output_tanh = torch.empty_like(output_norm)
        num_threads = batch_size * output_channels * height * width
        grid = (num_threads + 255) // 256
        tanh_kernel_cuda(
            input=output_norm, output=output_tanh,
            input_channels=input_channels, output_channels=output_channels, batch_size=batch_size, height=height, width=width,
            num_threads=num_threads,
            grid=grid, block=(256, 1, 1)
        )

        # HardSwish
        output_hard