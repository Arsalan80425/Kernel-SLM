import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for each operation
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void conv_transpose_kernel(const float* input, float* output, int batch_size, int in_channels, int height, int width, int out_channels, int kernel_size, int stride, int padding, int output_padding) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * height * width) return;

    int b = idx / (out_channels * height * width);
    int remaining = idx % (out_channels * height * width);
    int c_out = remaining / (height * width);
    remaining %= (height * width);
    int h_out = remaining / width;
    int w_out = remaining % width;

    int c_in = c_out / out_channels * in_channels;
    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in = h_in_start + kh;
        if (h_in < 0 || h_in >= height) continue;
        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_in = w_in_start + kw;
            if (w_in < 0 || w_in >= width) continue;
            sum += input[b * in_channels * height * width + c_in * height * width + h_in * width + w_in];
        }
    }
    output[idx] = sum / (kernel_size * kernel_size);
}

__global__ void min_cuda_kernel(const float* input, float* output, int batch_size, int channels, int height, int width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * channels * height) return;

    int b = idx / (channels * height);
    int remaining = idx % (channels * height);
    int c = remaining / height;
    int h = remaining % height;

    float min_val = INFINITY;
    for (int w = 0; w < width; ++w) {
        float val = input[b * channels * height * width + c * height * width + h * width + w];
        min_val = fminf(min_val, val);
    }
    output[b * channels * height + c * height + h] = min_val;
}

__global__ void sum_cuda_kernel(const float* input, float* output, int batch_size, int channels, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * channels) return;

    int b = idx / channels;
    int c = idx % channels;

    float sum = 0.0f;
    for (int h = 0; h < height; ++h) {
        sum += input[b * channels * height + c * height + h];
    }
    output[b * channels + c] = sum;
}

__global__ void gelu_cuda_kernel(const float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float x = input[idx];
    float cdf = 0.5f * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    output[idx] = x * cdf;
}

__global__ void add_bias_kernel(const float* input, const float* bias, float* output, int size, int bias_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    int b = idx / bias_dim;
    int remaining = idx % bias_dim;
    int c = remaining / (bias_dim / bias_dim);
    int h = (remaining % (bias_dim / bias_dim)) / (bias_dim / bias_dim);
    int w = remaining % (bias_dim / bias_dim);

    output[idx] = input[idx] + bias[b * bias_dim + c * (bias_dim / bias_dim) + h * (bias_dim / bias_dim) + w];
}

torch::Tensor conv_transpose_cuda(torch::Tensor input, int out_channels, int kernel_size, int stride, int padding, int output_padding) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int height = input.size(2);
    int width = input.size(3);

    auto output = torch::empty({batch_size, out_channels, height + output_padding, width + output_padding}, input.options());
    int total_elements = output.numel();

    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size, in_channels, height, width,
        out_channels, kernel_size, stride, padding, output_padding
    );

    return output;
}

torch::Tensor min_cuda(torch::Tensor input) {
    int batch_size = input.size(0);
    int channels = input.size(1);
    int height = input.size(2);
    int width = input.size(3);

    auto output = torch::empty({batch_size, channels, height}, input.options());
    int total_elements = output.numel();

    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    min_cuda_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size, channels, height, width
    );

    return output;
}

torch::Tensor sum_cuda(torch::Tensor input) {
    int batch_size = input.size(0);
    int channels = input.size(1);
    int height = input.size(2);

    auto output = torch::empty({batch_size, channels}, input.options());
    int total_elements = output.numel();

    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    sum_cuda_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size, channels, height
    );

    return output;
}

torch::Tensor gelu_cuda(torch::Tensor input) {
    int size = input.numel();
    auto output = torch::empty_like(input);
    int block_size = 256;
    int grid_size = (size + block_size - 1) / block_size;

    gelu_cuda_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        size
    );

    return output;
}

torch::Tensor add_bias_cuda(torch::Tensor input, torch::Tensor bias) {
    int size = input.numel();
    int bias_dim = bias.size(0);

    auto output = torch::empty_like(input);
    int block_size = 256;
    int grid_size = (size + block_size - 1) / block_size;

    add_bias_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        size,
        bias_dim
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_cuda(torch::Tensor input, int out_channels, int kernel_size, int stride, int padding, int output_padding);
torch::Tensor min_cuda(torch::Tensor input);
torch::Tensor sum_cuda(torch::Tensor input);
torch::Tensor gelu_cuda(torch::Tensor input);
torch::Tensor add_bias_cuda(torch::Tensor input, torch::Tensor bias);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=[
        'conv_transpose_cuda', 'min_cuda', 'sum_cuda', 'gelu_cuda', 'add_bias_cuda'
    ],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = custom_ops.conv_transpose_cuda(x, self.conv_transpose.out_channels, self.conv_transpose.kernel_size[0], self.conv_transpose.stride[0], self.conv_transpose.padding[0], self.conv_transpose.output_padding[0])
        x = custom_ops.min_cuda(x)
        x = custom_ops.sum_cuda(x)
        x = custom_ops.gelu_cuda(x)
        x = custom_ops.add_bias_cuda(x, self.bias)
        return x