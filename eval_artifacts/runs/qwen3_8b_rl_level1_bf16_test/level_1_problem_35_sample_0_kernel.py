import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused GroupNorm
source = """
#include <torch/extension.h>

__global__ void group_norm_kernel(const float* input, float* output, const float* gamma, const float* beta, 
                                 int N, int C, int H, int W, int num_groups, float eps) {
    int group_idx = blockIdx.x;
    int n = group_idx / (H * W * num_groups);
    int remaining = group_idx % (H * W * num_groups);
    int hw = remaining / num_groups;
    int hw_idx = remaining % num_groups;
    int c_start = hw_idx * (C / num_groups);
    int c_end = (hw_idx + 1) * (C / num_groups);

    float sum = 0.0f, sum_sq = 0.0f;
    for (int c = c_start; c < c_end; ++c) {
        int idx = n * C * H * W + c * H * W + hw;
        float val = input[idx];
        sum += val;
        sum_sq += val * val;
    }

    float mean = sum / (c_end - c_start);
    float var = (sum_sq / (c_end - c_start)) - (mean * mean);
    float inv_std = rsqrtf(var + eps);

    for (int c = c_start; c < c_end; ++c) {
        int idx = n * C * H * W + c * H * W + hw;
        float normalized = (input[idx] - mean) * inv_std;
        output[idx] = gamma[c] * normalized + beta[c];
    }
}

torch::Tensor group_norm_cuda(torch::Tensor input, int num_groups, torch::Tensor gamma, torch::Tensor beta, float eps) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    auto output = torch::empty_like(input);
    const int block_size = C / num_groups;
    int num_blocks = N * H * W * num_groups;
    group_norm_kernel<<<num_blocks, block_size>>>(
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
torch::Tensor group_norm_cuda(torch::Tensor input, int num_groups, torch::Tensor gamma, torch::Tensor beta, float eps);
"""

# Load the CUDA extension
group_norm_extension = load_inline(
    name='group_norm_extension',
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
        return group_norm_extension.group_norm_cuda(x, self.gn.num_groups, self.gn.weight, self.gn.bias, self.gn.eps)