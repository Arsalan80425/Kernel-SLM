import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM + GroupNorm
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void groupnorm_kernel(const float* input, const float* weight, const float* bias, float* output, int N, int G, int C, int H, int W, float eps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * G) return;

    int n = idx / G;
    int g = idx % G;
    int c = g * C / H / W;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int h = threadIdx.x; h < H; h += blockDim.x) {
        for (int w = threadIdx.y; w < W; w += blockDim.y) {
            int input_idx = n * C * H * W + c * H * W + h * W + w;
            float val = input[input_idx];
            sum += val;
            sum_sq += val * val;
        }
    }

    float mean = sum / (H * W);
    float var = sum_sq / (H * W) - mean * mean;
    float inv_std = rsqrtf(var + eps);

    for (int h = threadIdx.x; h < H; h += blockDim.x) {
        for (int w = threadIdx.y; w < W; w += blockDim.y) {
            int input_idx = n * C * H * W + c * H * W + h * W + w;
            float val = input[input_idx] - mean;
            val = val * inv_std;
            val = val * weight[g] + bias[g];
            output[input_idx] = val;
        }
    }
}

torch::Tensor groupnorm_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float eps) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int G = weight.size(0);

    auto output = torch::empty_like(input);
    int block_size = 256;
    dim3 grid(N * G);
    dim3 block(block_size, block_size);

    groupnorm_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, G, C, H, W,
        eps
    );

    return output;
}

// CUDA kernel for fused min and bias addition
__global__ void min_bias_kernel(const float* input, const float* bias, float* output, int N, int G, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * G) return;

    int n = idx / G;
    int g = idx % G;
    int c = g * C / H / W;

    float min_val = INFINITY;

    for (int h = threadIdx.x; h < H; h += blockDim.x) {
        for (int w = threadIdx.y; w < W; w += blockDim.y) {
            int input_idx = n * C * H * W + c * H * W + h * W + w;
            min_val = fminf(min_val, input[input_idx]);
        }
    }

    for (int h = threadIdx.x; h < H; h += blockDim.x) {
        for (int w = threadIdx.y; w < W; w += blockDim.y) {
            int input_idx = n * C * H * W + c * H * W + h * W + w;
            output[input_idx] = min_val + bias[g];
        }
    }
}

torch::Tensor min_bias_cuda(torch::Tensor input, torch::Tensor bias) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int G = bias.size(0);

    auto output = torch::empty_like(input);
    int block_size = 256;
    dim3 grid(N * G);
    dim3 block(block_size, block_size);

    min_bias_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, G, C, H, W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor groupnorm_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float eps);
torch::Tensor min_bias_cuda(torch::Tensor input, torch::Tensor bias);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['groupnorm_cuda', 'min_bias_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, bias_shape):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.group_norm = nn.GroupNorm(num_groups, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = custom_ops.groupnorm_cuda(x, self.gemm.weight, self.gemm.bias, self.group_norm.eps)
        x = custom_ops.min_bias_cuda(x, self.bias)
        return x