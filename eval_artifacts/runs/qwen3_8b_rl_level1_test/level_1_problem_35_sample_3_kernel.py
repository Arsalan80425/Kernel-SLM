import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused GroupNorm
source = """
#include <torch/extension.h>

__global__ void group_norm_kernel(const float* input, float* output, const float* gamma, const float* beta, 
                                 int N, int C, int H, int W, int G, float eps) {
    int group = blockIdx.x / N;
    int n = blockIdx.x % N;
    int c_start = group * C / G;
    int c_end = (group + 1) * C / G;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    // Compute mean and variance
    for (int c = c_start; c < c_end; ++c) {
        int idx = n * C * H * W + c * H * W;
        for (int i = 0; i < H; ++i) {
            for (int j = 0; j < W; ++j) {
                sum += input[idx];
                sum_sq += input[idx] * input[idx];
                idx += W;
            }
        }
    }

    float mean = sum / (c_end - c_start) / (H * W);
    float var = (sum_sq / (c_end - c_start) / (H * W)) - mean * mean;

    // Apply normalization and affine transformation
    for (int c = c_start; c < c_end; ++c) {
        int idx = n * C * H * W + c * H * W;
        float inv_std = rsqrtf(var + eps);
        for (int i = 0; i < H; ++i) {
            for (int j = 0; j < W; ++j) {
                float val = (input[idx] - mean) * inv_std;
                val = val * gamma[c] + beta[c];
                output[idx] = val;
                idx += W;
            }
        }
    }
}

torch::Tensor group_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, int num_groups, float eps) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    auto output = torch::empty_like(input);
    int grid_size = N * num_groups;

    group_norm_kernel<<<grid_size, 1>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        gamma.const_data_ptr<float>(),
        beta.const_data_ptr<float>(),
        N, C, H, W, num_groups, eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor group_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, int num_groups, float eps);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['group_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_features: int, num_groups: int):
        super().__init__()
        self.gn = nn.GroupNorm(num_groups=num_groups, num_channels=num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_ops.group_norm_cuda(x, self.gn.weight, self.gn.bias, self.gn.num_groups, self.gn.eps)