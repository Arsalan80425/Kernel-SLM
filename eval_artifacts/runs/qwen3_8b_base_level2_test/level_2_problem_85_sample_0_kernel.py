```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl

# Triton kernel for convolution
@triton.jit
def conv_kernel(
    in_ptr, out_ptr, weight_ptr, bias_ptr,
    in_channels, out_channels, kernel_size,
    stride, padding, dilation,
    batch_size, height, width,
    num_blocks, block_size,
    num_warps=4, num_stages=4
):
    # Each thread handles a single output element
    pid = tl.program_id(0)
    block_id = pid // (block_size * block_size)
    block_idx = pid % (block_size * block_size)
    block_row = block_idx // block_size
    block_col = block_idx % block_size

    # Compute the output position
    out_h = block_row * block_size
    out_w = block_col * block_size
    out_idx = out_h * width + out_w

    # Compute the input positions
    in_h_start = out_h * stride - padding
    in_w_start = out_w * stride - padding
    in_h_end = in_h_start + kernel_size * dilation
    in_w_end = in_w_start + kernel_size * dilation

    # Initialize accumulator
    acc = tl.zeros((block_size, block_size), dtype=tl.float32)

    # Iterate over the kernel
    for k in range(kernel_size):
        for i in range(block_size):
            for j in range(block_size):
                in_h = in_h_start + i * dilation
                in_w = in_w_start + j * dilation
                in_idx = (in_h * width + in_w) + (block_id % batch_size) * height * width + (block_id // batch_size) * in_channels
                in_val = tl.load(in_ptr + in_idx, mask=(in_h >= 0) & (in_h < height) & (in_w >= 0) & (in_w < width))
                weight_idx = (k * out_channels + i * block_size + j) + (block_id % batch_size) * out_channels * kernel_size
                weight_val = tl.load(weight_ptr + weight_idx)
                acc[i, j] += in_val * weight_val

    # Apply bias
    if bias_ptr is not None:
        bias_idx = block_id % out_channels
        bias_val = tl.load(bias_ptr + bias_idx)
        acc += bias_val

    # Store the result
    out_idx = out_idx + (block_id % batch_size) * out_channels * height * width + (block_id // batch_size) * out_channels * height * width
    tl.store(out_ptr + out_idx, acc)

# Triton kernel for group normalization
@triton.jit
def group_norm_kernel(
    in_ptr, out_ptr, gamma_ptr, beta_ptr,
    in_channels, num_groups, group_size,
    batch_size, height, width,
    num_blocks, block_size,
    num_warps=4, num_stages=4
):
    pid = tl.program_id(0)
    block_id = pid // (block_size * block_size)
    block_idx = pid % (block_size * block_size)
    block_row = block_idx // block_size
    block_col = block_idx % block_size

    # Compute the input position
    in_h = block_row * block_size
    in_w = block_col * block_size
    in_idx = in_h * width + in_w

    # Compute the group index
    group_idx = (block_id % batch_size) % num_groups
    group_start = group_idx * group_size
    group_end = group_start + group_size

    # Compute mean and variance
    mean = tl.zeros((block_size, block_size), dtype=tl.float32)
    var = tl.zeros((block_size, block_size), dtype=tl.float32)
    for i in range(block_size):
        for j in range(block_size):
            in_idx = in_h * width + in_w + (block_id % batch_size) * height * width + (block_id // batch_size) * in_channels
            in_val = tl.load(in_ptr + in_idx, mask=(in_h >= 0) & (in_h < height) & (in_w >= 0) & (in_w < width))
            mean[i, j] += in_val
            var[i, j] += in_val * in_val

    mean = mean / (block_size * block_size)
    var = var / (block_size * block_size) - mean * mean

    # Normalize
    for i in range(block_size):
        for j in range(block_size):
            in_val = tl.load(in_ptr + in_idx, mask=(in_h >= 0) & (in_h < height) & (in_w >= 0) & (in_w < width))
            norm_val = (in_val - mean[i, j]) / tl.sqrt(var[i, j] + 1e-5)
            out_val = norm_val * tl.load(gamma_ptr + group_idx) + tl.load(beta_ptr + group_idx)
            out_idx = in_h * width + in_w + (block_id % batch_size) * height * width + (block_id // batch_size) * in_channels
            tl.store(out_ptr + out_idx, out_val)

# Triton kernel for max pooling
@triton.jit
def maxpool_kernel(
    in_ptr, out_ptr,
    in_channels, out_channels, kernel_size,
    stride, padding,
    batch_size, height, width,
    num_blocks, block_size,
    num_warps=4, num_stages=4
):
    pid = tl.program_id(0)
    block_id = pid // (block_size * block_size)
    block_idx = pid % (block_size * block_size)
    block_row = block_idx // block_size
    block_col = block_idx % block_size

    # Compute the output position
    out_h = block_row * block_size
    out_w = block_col * block_size
    out_idx = out_h * width + out_w

    # Compute the input positions
    in_h_start = out_h * stride - padding
    in_w_start = out_w * stride - padding
    in_h_end = in_h_start + kernel_size
    in_w_end = in_w_start + kernel_size

    # Initialize max value
    max_val = tl.zeros((block_size, block_size), dtype=tl.float32)

    # Iterate over the kernel
    for i in range(block_size):
        for j in range(block_size):
            in_h = in_h_start + i
            in_w = in_w_start + j
            in_idx = (in_h * width + in_w) + (block_id % batch_size) * height * width + (block_id // batch_size) * in_channels
            in_val = tl.load(in_ptr + in_idx, mask=(in_h >= 0) & (in_h < height) & (in_w >= 0) & (in_w < width))
            max_val[i, j] = tl.max(max_val[i, j], in_val)

    # Store the result
    out_idx = out_idx + (block_id % batch_size) * out_channels * height * width + (block_id // batch_size) * out_channels * height * width
    tl.store(out_ptr + out_idx, max_val)

# Triton kernel for clamp
@triton.jit
def clamp_kernel(
    in_ptr, out_ptr,
    clamp_min, clamp_max,
    batch_size, height, width,
    num_blocks, block_size,
    num_warps=4, num_stages=4
):
    pid = tl.program_id(0)
    block_id = pid // (block_size * block_size)
    block_idx = pid % (block_size * block_size)
    block_row = block_idx // block_size
    block_col = block_idx % block_size

    # Compute the input position
    in_h = block_row * block_size
    in_w = block_col * block_size
    in_idx = in_h * width + in_w

    # Clamp the value
    in_val = tl.load(in_ptr + in_idx, mask=(in_h >= 0) & (in_h < height) & (in_w >= 0) & (in_w < width))
    out_val = tl.maximum(tl.minimum(in_val, clamp_max), clamp_min)
    out_idx = in_h * width + in_w + (block_id % batch_size) * height * width + (block_id // batch_size) * in_channels
    tl.store(out_ptr + out_idx, out_val)

# Load inline CUDA C++ kernels
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <stdio.h>

__global__ void conv_kernel(
    float* in, float* out, float* weight, float* bias,
    int in_channels, int out_channels, int kernel_size,
    int stride, int padding, int dilation,
    int batch_size, int height, int width,
    int num_blocks, int block_size
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int block_id = pid / (block_size * block_size);
    int block_idx = pid % (block_size * block_size);
    int block_row = block_idx / block_size;
    int block_col = block_idx % block_size;

    int out_h = block_row * block_size;
    int out_w = block_col * block_size;
    int out_idx = out_h * width + out_w;

    int in_h_start = out_h * stride - padding;
    int in_w_start = out_w * stride - padding;
    int in_h_end = in_h_start + kernel_size * dilation;
    int in_w_end = in_w_start + kernel_size * dilation;

    float acc[block_size][block_size] = {0};

    for (int k = 0; k < kernel_size; k++) {
        for (int i = 0; i < block_size; i++) {
            for (int j = 0; j < block_size; j++) {
                int in_h = in_h_start + i * dilation;
                int in_w = in_w_start + j * dilation;
                int in_idx = (in_h * width + in_w) + (block_id % batch_size) * height * width + (block_id // batch_size) * in_channels;
                float in_val = in[in_idx];
                int weight_idx = (k * out_channels + i * block_size + j) + (block_id % batch_size) * out_channels * kernel_size;
                float weight_val = weight[weight_idx];
                acc[i][j] += in_val * weight_val;
            }
        }
    }

    if (bias != nullptr) {
        int bias_idx = block_id % out_channels;
        float bias_val = bias[bias_idx];
        for (int i = 0; i < block_size; i++) {
            for (int j = 0; j < block_size; j++) {
                acc[i][j] += bias_val;
            }
        }
    }

    int out_idx = out_idx + (block_id % batch_size) * out_channels * height * width + (block_id // batch_size) * out_channels * height * width;
    out[out_idx] = acc[block_row][block_col];
}

__global__ void group_norm_kernel(
    float* in, float* out, float* gamma, float* beta,
    int in_channels, int num_groups, int group_size,
    int batch_size, int height, int width,
    int num_blocks, int block_size
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int block_id = pid / (block_size * block_size);
    int block_idx = pid % (block_size * block_size);
    int block_row = block_idx / block_size;
    int block_col = block_idx % block_size;

    int in_h = block_row * block_size;
    int in_w = block_col * block_size;
    int in_idx = in_h * width + in_w;

    int group_idx = (block_id % batch_size) % num_groups;
    int group_start = group_idx * group_size;
    int group_end = group_start + group_size;

    float mean[block_size][block_size] = {0};
    float var[block_size][block_size] = {0};

    for (int i = 0; i < block_size; i++) {
        for (int j = 0; j < block_size; j++) {
            int in_idx = in_h * width + in_w + (block_id % batch_size) * height * width + (block_id // batch_size) * in_channels;
            float in_val = in[in_idx];
            mean[i][j] += in_val;
            var[i][j] += in_val * in_val;
        }
    }

    float mean_val = 0.0f;
    float var_val = 0.0f;
    for (int i = 0; i < block_size; i++) {
        for (int j = 0; j < block_size; j++) {
            mean_val += mean[i][j];
            var_val += var[i][j];
        }
    }

    mean_val /= (block_size * block_size);
    var_val /= (block_size * block_size);
    var_val -= mean_val * mean_val;

    for (int i = 0; i < block_size; i++) {
        for (int j = 0; j < block_size; j++) {
            int in_idx = in_h * width + in_w + (block_id % batch_size) * height * width + (block_id // batch_size) * in_channels;
            float in_val = in[in_idx];
            float norm_val = (in_val - mean_val) / sqrtf(var_val + 1e-5);
            float out_val = norm_val * gamma[group_idx] + beta[group_idx];
            int out_idx = in_h * width + in_w + (block_id % batch_size) * height * width + (block_id // batch_size) * in_channels;
            out[out_idx] = out_val;
        }
    }
}

__global__ void maxpool_kernel(
    float* in, float* out,
    int in_channels, int out_channels, int kernel_size,
    int stride, int padding,
    int batch_size, int height, int width,
    int num_blocks, int block_size
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int block_id = pid / (block_size * block_size);
    int block_idx = pid % (block_size * block_size);
    int block_row = block_idx / block_size;
    int block_col = block_idx % block_size;

    int out_h = block_row * block_size;
    int out_w = block_col * block_size;
    int out_idx = out_h * width + out_w;

    int in_h_start = out_h * stride - padding;
    int in_w_start = out_w * stride - padding;
    int in_h_end = in_h_start + kernel_size;
    int in_w_end = in_w_start + kernel_size;

    float max_val[block_size][block_size] = {0};

    for (int i = 0; i < block_size; i++) {
        for (int j = 0; j < block_size; j++) {
            int in_h = in_h_start + i;
            int in_w = in_w_start + j;
            int in_idx = (in_h * width + in_w) + (block_id % batch_size) * height * width + (block_id // batch_size) * in_channels;
            float in_val = in[in_idx];
            max_val[i][j] = fmaxf(max_val[i][j], in_val);
        }
    }

    int out_idx = out_idx + (block_id % batch_size) * out_channels * height * width + (block_id // batch_size) * out_channels * height * width;
    out[out_idx] = max_val[block_row][block_col];
}

__global__ void clamp_kernel(
    float* in, float* out,
    float clamp_min, float clamp_max,
    int batch_size, int height, int width,
    int num_blocks, int block_size
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int block_id = pid / (block_size * block_size);
    int block_idx = pid % (block_size * block_size);
    int block_row = block_idx / block_size;
    int block_col = block_idx % block_size;

    int in_h = block_row * block_size;
    int in_w = block_col * block_size;
    int in_idx = in_h * width + in_w;

    float in_val = in[in_idx];
    float out_val = fmaxf(fminf(in_val, clamp_max), clamp_min);
    int out_idx = in_h * width + in_w + (block_id % batch_size) * height * width + (block_id // batch_size) * in_channels;
    out[out_idx] = out_val;
}
"""

# Load the CUDA C++ kernels
model_new = load_inline(
    name="model_new",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=[
        "conv_kernel",
        "group_norm_kernel",
        "maxpool_kernel",
        "clamp_kernel"
    ],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups, scale_shape, maxpool_kernel_size, clamp_min, clamp_max):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.num_groups = num_groups
        self.scale_shape = scale_shape
        self.maxpool_kernel_size = maxpool_kernel_size
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

        # Initialize weights and biases
        self.weight = torch.nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size))
        self.bias = torch.nn.Parameter(torch.randn(out_channels))
        self.gamma = torch.nn.Parameter(torch.randn(out_channels, 1, 1))
        self.beta = torch.nn.Parameter(torch.randn(out_channels, 1, 1))
        self.scale = torch.nn.Parameter(torch.ones(*scale_shape))

    def forward(self, x):
        # Convolution
        batch_size, in_channels, height, width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = 1
        padding = (kernel_size - 1) // 2
        dilation = 1

        # Compute output size
        out_height = (height + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
        out_width = (width + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1

        # Allocate output
        out = torch.empty(batch_size, out_channels, out_height, out_width, device=x.device, dtype