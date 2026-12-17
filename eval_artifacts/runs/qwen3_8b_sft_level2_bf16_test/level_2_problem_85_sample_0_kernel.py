import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for each operation
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

// Convolution kernel
__global__ void conv2d_kernel(const float* input, float* output, const float* weight, const float* bias,
                              int batch_size, int input_channels, int input_height, int input_width,
                              int kernel_size, int stride, int padding) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * input_channels * input_height * input_width;
    if (idx >= total_elements) return;

    // Calculate spatial indices
    int n = idx / (input_channels * input_height * input_width);
    int c_in = (idx / (input_height * input_width)) % input_channels;
    int h = (idx / input_width) % input_height;
    int w = idx % input_width;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in = h + kh - padding;
        if (h_in < 0 || h_in >= input_height) continue;
        
        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_in = w + kw - padding;
            if (w_in < 0 || w_in >= input_width) continue;
            
            int c_out = c_in;
            for (int i = 0; i < kernel_size; ++i) {
                c_out = c_out * kernel_size + i;
            }
            
            sum += input[n * input_channels * input_height * input_width +
                        c_in * input_height * input_width +
                        h_in * input_width +
                        w_in] * weight[c_out * kernel_size + kh * kernel_size + kw];
        }
    }

    output[idx] = sum + bias[c_out];
}

// GroupNorm kernel
__global__ void group_norm_kernel(const float* input, float* output, const float* gamma, const float* beta,
                                  int N, int C, int H, int W, int G) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * H * W;
    if (idx >= total_elements) return;

    // Calculate group and channel indices
    int n = idx / (C * H * W);
    int c = (idx / (H * W)) % C;
    int g = c / G;
    int c_in_group = c % G;

    // Calculate input and output pointers
    int input_offset = n * C * H * W + c * H * W;
    int output_offset = n * C * H * W + c * H * W;

    // Compute mean and variance
    float sum = 0.0f, sum_sq = 0.0f;
    for (int h = 0; h < H; ++h) {
        for (int w = 0; w < W; ++w) {
            sum += input[input_offset + h * W + w];
            sum_sq += input[input_offset + h * W + w] * input[input_offset + h * W + w];
        }
    }

    float mean = sum / (H * W);
    float var = sum_sq / (H * W) - mean * mean;

    // Apply normalization and affine transform
    for (int h = 0; h < H; ++h) {
        for (int w = 0; w < W; ++w) {
            int input_idx = input_offset + h * W + w;
            int output_idx = output_offset + h * W + w;
            
            float normalized = (input[input_idx] - mean) / sqrtf(var + 1e-5f);
            output[output_idx] = normalized * gamma[c_in_group] + beta[c_in_group];
        }
    }
}

// Clamp kernel
__global__ void clamp_kernel(const float* input, float* output, float min_val, float max_val, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = fminf(fmaxf(input[idx], min_val), max_val);
    }
}

// CUDA wrapper functions
torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                          int kernel_size, int stride, int padding) {
    auto output = torch::empty_like(input);
    int total_elements = input.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        input.size(0), input.size(1), input.size(2), input.size(3),
        kernel_size, stride, padding
    );

    return output;
}

torch::Tensor group_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta,
                              int num_groups) {
    auto output = torch::empty_like(input);
    int total_elements = input.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    int N = input.size(0), C = input.size(1), H = input.size(2), W = input.size(3);
    int G = num_groups;

    group_norm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        N, C, H, W, G
    );

    return output;
}

torch::Tensor clamp_cuda(torch::Tensor input, float min_val, float max_val) {
    auto output = torch::empty_like(input);
    int total_elements = input.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    clamp_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        min_val, max_val,
        total_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                          int kernel_size, int stride, int padding);
torch::Tensor group_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta,
                              int num_groups);
torch::Tensor clamp_cuda(torch::Tensor input, float min_val, float max_val);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv2d_cuda', 'group_norm_cuda', 'clamp_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups, scale_shape, maxpool_kernel_size, clamp_min, clamp_max):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.group_norm = nn.GroupNorm(num_groups, out_channels)
        self.scale = nn.Parameter(torch.ones(scale_shape))
        self.maxpool = nn.MaxPool2d(kernel_size=maxpool_kernel_size)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        x = custom_ops.conv2d_cuda(x, self.conv.weight, self.conv.bias, self.conv.kernel_size[0], self.conv.stride[0], self.conv.padding[0])
        x = custom_ops.group_norm_cuda(x, self.scale, torch.zeros_like(self.scale), self.group_norm.num_groups)
        x = x * self.scale
        x = custom_ops.maxpool(x, self.maxpool.kernel_size, self.maxpool.stride, self.maxpool.padding)
        x = custom_ops.clamp_cuda(x, self.clamp_min, self.clamp_max)
        return x