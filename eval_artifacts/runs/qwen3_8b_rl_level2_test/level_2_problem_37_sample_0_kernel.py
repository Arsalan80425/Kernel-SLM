import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for linear, Swish, bias, and GroupNorm
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_swish_add_bias_kernel(const float* input, const float* bias, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        float swish = x * (1.0f / (1.0f + expf(-x)));
        output[idx] = swish + bias[idx];
    }
}

torch::Tensor fused_swish_add_bias_cuda(torch::Tensor input, torch::Tensor bias) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_swish_add_bias_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements
    );
    return output;
}

torch::Tensor group_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, int num_groups, float eps) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    auto output = torch::empty_like(input);
    int num_elements = N * C * H * W;

    __global__ void group_norm_kernel(const float* input, float* output, const float* gamma, const float* beta, int N, int C, int H, int W, int G, float eps) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= num_elements) return;

        int n = idx / (C * H * W);
        int c = (idx / (H * W)) % C;
        int hw = idx % (H * W);
        int g = (n * C + c) / G;

        int group_size = C / G;
        int group_start_n = n * group_size;
        int group_start_c = c - g * group_size;
        int group_end_c = group_start_c + group_size;

        float sum_x = 0.0f, sum_x2 = 0.0f;
        for (int i = group_start_n; i < N; ++i) {
            for (int j = group_start_c; j < group_end_c; ++j) {
                int hw_idx = hw;
                for (int h = 0; h < H; ++h) {
                    for (int w = 0; w < W; ++w) {
                        int idx_in = i * C * H * W + j * H * W + h * W + w;
                        sum_x += input[idx_in];
                        sum_x2 += input[idx_in] * input[idx_in];
                        hw_idx += H * W;
                    }
                }
            }
        }

        float mean = sum_x / (group_size * H * W);
        float var = (sum_x2 / (group_size * H * W)) - mean * mean;
        float inv_std = rsqrtf(var + eps);

        for (int i = group_start_n; i < N; ++i) {
            for (int j = group_start_c; j < group_end_c; ++j) {
                int hw_idx = hw;
                for (int h = 0; h < H; ++h) {
                    for (int w = 0; w < W; ++w) {
                        int idx_in = i * C * H * W + j * H * W + h * W + w;
                        float normalized = (input[idx_in] - mean) * inv_std;
                        output[idx_in] = normalized * gamma[j] + beta[j];
                        hw_idx += H * W;
                    }
                }
            }
        }
    }

    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    group_norm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        N, C, H, W,
        num_groups,
        eps
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_swish_add_bias_cuda(torch::Tensor input, torch::Tensor bias);
torch::Tensor group_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, int num_groups, float eps);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_swish_add_bias_cuda', 'group_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, bias_shape):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.group_norm = nn.GroupNorm(num_groups, out_features)

    def forward(self, x):
        x = custom_ops.fused_swish_add_bias_cuda(self.matmul(x), self.bias)
        x = custom_ops.group_norm_cuda(x, self.group_norm.weight, self.group_norm.bias, self.group_norm.num_groups, self.group_norm.eps)
        return x