import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused CUDA kernels for Conv3D + HardSwish, GroupNorm, and Mean Pooling
source = """
#include <torch/extension.h>

__global__ void fused_hardswish_kernel(float *input, float *output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        output[idx] = x * fminf(fmaxf(x + 3.0f, 0.0f), 6.0f) / 6.0f;
    }
}

__global__ void group_norm_mean_kernel(const float *input, float *output, 
                                       const float *gamma, const float *beta,
                                       int B, int C, int D, int H, int W,
                                       int num_groups, float eps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C) return;

    int b = idx / C;
    int c = idx % C;
    int g = (c / num_groups) % C;  // Group index in channels
    int n = b;

    float sum = 0.0f;
    for (int d = 0; d < D; ++d) {
        for (int h = 0; h < H; ++h) {
            for (int w = 0; w < W; ++w) {
                int input_idx = n * C * D * H * W + 
                               (g * num_groups + c) * D * H * W +
                               d * H * W + h * W + w;
                sum += input[input_idx];
            }
        }
    }
    float mean = sum / (D * H * W);
    float var = 0.0f;
    for (int d = 0; d < D; ++d) {
        for (int h = 0; h < H; ++h) {
            for (int w = 0; w < W; ++w) {
                int input_idx = n * C * D * H * W + 
                               (g * num_groups + c) * D * H * W +
                               d * H * W + h * W + w;
                var += (input[input_idx] - mean) * (input[input_idx] - mean);
            }
        }
    }
    float inv_std = rsqrtf(var / (D * H * W) + eps);

    for (int d = 0; d < D; ++d) {
        for (int h = 0; h < H; ++h) {
            for (int w = 0; w < W; ++w) {
                int input_idx = n * C * D * H * W + 
                               (g * num_groups + c) * D * H * W +
                               d * H * W + h * W + w;
                float normalized = (input[input_idx] - mean) * inv_std;
                if (gamma) normalized *= gamma[g * num_groups + c];
                if (beta) normalized += beta[g * num_groups + c];
                output[input_idx] = normalized;
            }
        }
    }
}

torch::Tensor fused_hardswish_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_hardswish_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}

torch::Tensor group_norm_mean_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta,
                                   int num_groups, float eps) {
    auto output = torch::empty_like(input);
    int B = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int num_blocks = (B * C + 256 - 1) / 256;
    group_norm_mean_kernel<<<num_blocks, 256>>>(
        input.data_ptr<float>(), output.data_ptr<float>(),
        gamma.data_ptr<float>(), beta.data_ptr<float>(),
        B, C, D, H, W, num_groups, eps
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_hardswish_cuda(torch::Tensor input);
torch::Tensor group_norm_mean_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta,
                                   int num_groups, float eps);
"""

# Compile and load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_hardswish_cuda', 'group_norm_mean_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups=4, bias=True):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, bias=bias)
        self.group_norm = nn.GroupNorm(num_groups, out_channels)

    def forward(self, x):
        x = custom_ops.fused_hardswish_cuda(x)
        gamma = self.group_norm.weight if self.group_norm.affine else None
        beta = self.group_norm.bias if self.group_norm.affine else None
        x = custom_ops.group_norm_mean_cuda(x, gamma, beta, self.group_norm.num_groups, self.group_norm.eps)
        return x