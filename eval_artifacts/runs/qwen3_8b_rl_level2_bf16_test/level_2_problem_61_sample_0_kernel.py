import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for ConvTranspose3d, ReLU, and GroupNorm
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

// ConvTranspose3d kernel
__global__ void conv_transpose3d_kernel(const float* input, float* output, 
                                       int in_channels, int out_channels,
                                       int kernel_d, int kernel_h, int kernel_w,
                                       int stride_d, int stride_h, int stride_w,
                                       int input_d, int input_h, int input_w,
                                       int output_d, int output_h, int output_w,
                                       int batch_size) {
    int idx = blockIdx.x;
    int batch = idx / output_d / output_h / output_w;
    int d = idx % output_d;
    int remaining = idx % output_d;
    int h = remaining / output_w;
    remaining %= output_w;
    int w = remaining;

    if (batch >= batch_size || d >= output_d || h >= output_h || w >= output_w) return;

    int input_d_start = d * stride_d - (kernel_d / 2);
    int input_h_start = h * stride_h - (kernel_h / 2);
    int input_w_start = w * stride_w - (kernel_w / 2);

    float sum = 0.0f;
    for (int k = 0; k < kernel_d; ++k) {
        for (int j = 0; j < kernel_h; ++j) {
            for (int i = 0; i < kernel_w; ++i) {
                int input_d_pos = input_d_start + k;
                int input_h_pos = input_h_start + j;
                int input_w_pos = input_w_start + i;
                if (input_d_pos >= 0 && input_d_pos < input_d &&
                    input_h_pos >= 0 && input_h_pos < input_h &&
                    input_w_pos >= 0 && input_w_pos < input_w) {
                    int input_idx = batch * in_channels * input_d * input_h * input_w +
                                    k * in_channels * input_h * input_w +
                                    j * in_channels * input_w +
                                    i * in_channels;
                    sum += input[input_idx];
                }
            }
        }
    }

    int output_idx = batch * out_channels * output_d * output_h * output_w +
                     d * out_channels * output_h * output_w +
                     h * out_channels * output_w +
                     w;
    output[output_idx] = sum / (kernel_d * kernel_h * kernel_w);
}

// ReLU kernel
__global__ void relu_kernel(float* input, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) input[idx] = fmaxf(input[idx], 0.0f);
}

// GroupNorm kernel
__global__ void group_norm_kernel(const float* input, float* output, 
                                  int N, int C, int H, int W, int G, 
                                  float eps, float* weight, float* bias) {
    int idx = blockIdx.x;
    int c = idx % C;
    int g = idx / C;

    if (g >= G) return;

    int n = idx / (G*C);
    int h = (idx % (G*C)) / C;
    int w = (idx % C) / G;

    int start = n * G * C * H * W + g * C * H * W + c * H * W + h * W + w;
    int N = 1;
    int C_per_group = C / G;

    __shared__ float s_data[128];
    float val = 0.0f;
    if (w < W) {
        val = input[start + w];
    }
    s_data[threadIdx.x] = val;
    __syncthreads();

    float sum = 0.0f;
    for (int i = 0; i < W; i += blockDim.x) {
        sum += s_data[i];
    }
    __syncthreads();

    float mean = sum / W;
    float sum_sq = 0.0f;
    for (int i = 0; i < W; i += blockDim.x) {
        sum_sq += s_data[i] * s_data[i];
    }
    __syncthreads();

    float variance = (sum_sq - sum*mean) / W;
    float inv_std = rsqrtf(variance + eps);

    for (int i = 0; i < W; i += blockDim.x) {
        float normalized = (s_data[i] - mean) * inv_std * weight[c] + bias[c];
        output[start + i] = normalized;
    }
}

// Wrapper functions
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, int in_channels, int out_channels,
                                    int kernel_size, int stride) {
    int input_d = input.size(2), input_h = input.size(3), input_w = input.size(4);
    int output_d = (input_d + 2*stride - kernel_size) / stride;
    int output_h = (input_h + 2*stride - kernel_size) / stride;
    int output_w = (input_w + 2*stride - kernel_size) / stride;

    auto output = torch::empty({input.size(0), out_channels, output_d, output_h, output_w}, input.options());
    int total_blocks = output.numel();

    conv_transpose3d_kernel<<<total_blocks, 1>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        in_channels, out_channels,
        kernel_size, kernel_size, kernel_size,
        stride, stride, stride,
        input_d, input_h, input_w,
        output_d, output_h, output_w,
        input.size(0)
    );

    return output;
}

torch::Tensor relu_cuda(torch::Tensor input) {
    int size = input.numel();
    int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    relu_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), size);
    return input;
}

torch::Tensor group_norm_cuda(torch::Tensor input, int num_groups, float eps, 
                             torch::Tensor weight, torch::Tensor bias) {
    int N = input.size(0), C = input.size(1), H = input.size(2), W = input.size(3);
    auto output = torch::empty_like(input);
    int total_blocks = N * num_groups * H * W;

    group_norm_kernel<<<total_blocks, 128>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W, num_groups, eps,
        weight.data_ptr<float>(), bias.data_ptr<float>()
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, int in_channels, int out_channels,
                                   int kernel_size, int stride);
torch::Tensor relu_cuda(torch::Tensor input);
torch::Tensor group_norm_cuda(torch::Tensor input, int num_groups, float eps, 
                              torch::Tensor weight, torch::Tensor bias);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda', 'relu_cuda', 'group_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, groups, bias=False):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, bias=bias)
        self.relu = nn.ReLU()
        self.group_norm = nn.GroupNorm(num_groups=groups, num_channels=out_channels)

    def forward(self, x):
        x = custom_ops.conv_transpose3d_cuda(x, self.conv_transpose.in_channels, self.conv_transpose.out_channels,
                                            self.conv_transpose.kernel_size[0], self.conv_transpose.stride)
        x = custom_ops.relu_cuda(x)
        x = custom_ops.group_norm_cuda(x, self.group_norm.num_groups, self.group_norm.eps,
                                      self.group_norm.weight, self.group_norm.bias)
        return x