```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for optimized operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

// Conv3d with CUDA
__global__ void conv3d_kernel(const float* input, const float* weight, float* output, 
                             int input_channels, int output_channels, 
                             int input_depth, int input_height, int input_width,
                             int kernel_size, int stride, int padding) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= output_channels * input_channels * input_height * input_width) return;

    int c_out = idx / (input_channels * input_height * input_width);
    int remainder = idx % (input_channels * input_height * input_width);
    int c_in = remainder / (input_height * input_width);
    int h_out = remainder % (input_height * input_width) / input_width;
    int w_out = remainder % input_width;

    float sum = 0.0f;
    for (int kd = -padding; kd <= kernel_size - padding; ++kd) {
        int d_in = h_out + kd;
        if (d_in < 0 || d_in >= input_depth) continue;
        for (int kh = -padding; kh <= kernel_size - padding; ++kh) {
            int h_in = h_out + kh;
            if (h_in < 0 || h_in >= input_height) continue;
            for (int kw = -padding; kw <= kernel_size - padding; ++kw) {
                int w_in = w_out + kw;
                if (w_in < 0 || w_in >= input_width) continue;
                sum += input[c_in * input_depth * input_height * input_width + 
                            d_in * input_height * input_width + 
                            h_in * input_width + 
                            w_in];
            }
        }
    }
    output[c_out * input_channels * input_height * input_width + c_in * input_height * input_width + 
           h_out * input_width + w_out] = sum * weight[c_out * input_channels + c_in];
}

torch::Tensor fused_conv3d_cuda(torch::Tensor input, torch::Tensor weight, 
                               int kernel_size, int stride, int padding) {
    int input_channels = input.size(1);
    int output_channels = weight.size(0);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_depth = (input_depth + 2 * padding - kernel_size) / stride + 1;
    int output_height = (input_height + 2 * padding - kernel_size) / stride + 1;
    int output_width = (input_width + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({input.size(0), output_channels, output_depth, output_height, output_width}, input.options());

    int num_blocks = output.numel() / 256 + (output.numel() % 256 != 0);
    conv3d_kernel<<<num_blocks, 256>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input_channels,
        output_channels,
        input_depth,
        input_height,
        input_width,
        kernel_size,
        stride,
        padding
    );
    return output;
}

// GroupNorm with CUDA
__global__ void group_norm_kernel(const float* input, float* output, const float* gamma, const float* beta, float eps, 
                                  int N, int C, int H, int W, int D, int groups) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * groups * H * W) return;

    int n = idx / (groups * H * W);
    int remainder = idx % (groups * H * W);
    int g = remainder / (H * W);
    int h = remainder % (H * W) / W;
    int w = remainder % W;

    int c_start = g * C / groups;
    int c_end = (g + 1) * C / groups;

    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int c = c_start; c < c_end; ++c) {
        int input_idx = n * C * H * W * D + c * H * W * D + h * W * D + w * D + d;
        sum += input[input_idx];
        sum_sq += input[input_idx] * input[input_idx];
    }

    float mean = sum / (c_end - c_start);
    float var = (sum_sq / (c_end - c_start)) - mean * mean;
    float inv_std = 1.0f / sqrtf(var + eps);

    for (int c = c_start; c < c_end; ++c) {
        int input_idx = n * C * H * W * D + c * H * W * D + h * W * D + w * D + d;
        float normalized = (input[input_idx] - mean) * inv_std;
        output[input_idx] = gamma[c] * normalized + beta[c];
    }
}

torch::Tensor group_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, float eps, int groups) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    auto output = torch::empty_like(input);
    int num_blocks = (N * groups * H * W + 255) / 256;
    group_norm_kernel<<<num_blocks, 256>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        gamma.const_data_ptr<float>(),
        beta.const_data_ptr<float>(),
        eps,
        N, C, H, W, D, groups
    );
    return output;
}

// Fused min, clamp, dropout
__global__ void fused_min_clamp_dropout_kernel(const float* input, float* output, float min_val, float max_val, 
                                              float dropout_p, int num_elements, int seed) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    float val = input[idx];
    val = fminf(val, min_val);
    val = fmaxf(val, min_val);
    val = (rand() % 100 < (100.0f * (1.0f - dropout_p))) ? val : 0.0f;
    output[idx] = val;
}

torch::Tensor fused_min_clamp_dropout_cuda(torch::Tensor input, float min_val, float max_val, float dropout_p) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    int seed = 42;
    int block_size = 256;
    int num_blocks = (num_elements + block_size - 1) / block_size;
    fused_min_clamp_dropout_kernel<<<num_blocks, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        min_val,
        max_val,
        dropout_p,
        num_elements,
        seed
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv3d_cuda(torch::Tensor input, torch::Tensor weight, 
                               int kernel_size, int stride, int padding);
torch::Tensor group_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, float eps, int groups);
torch::Tensor fused_min_clamp_dropout_cuda(torch::Tensor input, float min_val, float max_val, float dropout_p);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv3d_cuda', 'group_norm_cuda', 'fused_min_clamp_dropout_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, groups, min_value, max_value, dropout_p):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.norm = nn.GroupNorm(groups, out_channels)
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, x):
        x