import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for GroupNorm
source = """
#include <torch/extension.h>

__global__ void group_norm_kernel(const float* input, float* output, const float* gamma, const float* beta, int N, int C, int H, int W, int group_size, int num_groups, float eps) {
    int group_idx = blockIdx.x;
    int n = blockIdx.y;
    int c_start = group_idx * group_size;
    int c_end = min((group_idx + 1) * group_size, C);

    // Compute group statistics
    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int c = c_start; c < c_end; ++c) {
        for (int h = 0; h < H; ++h) {
            for (int w = 0; w < W; ++w) {
                int input_idx = n * C * H * W + c * H * W + h * W + w;
                float val = input[input_idx];
                sum += val;
                sum_sq += val * val;
            }
        }
    }

    float mean = sum / (group_size * H * W);
    float var = (sum_sq / (group_size * H * W) - mean * mean) + eps;

    // Normalize and apply affine transformation
    for (int c = c_start; c < c_end; ++c) {
        float gamma_val = gamma[c];
        float beta_val = beta[c];
        for (int h = 0; h < H; ++h) {
            for (int w = 0; w < W; ++w) {
                int input_idx = n * C * H * W + c * H * W + h * W + w;
                float val = input[input_idx];
                float normalized = (val - mean) / sqrtf(var);
                output[input_idx] = normalized * gamma_val + beta_val;
            }
        }
    }
}

torch::Tensor group_norm_cuda(torch::Tensor input, int num_groups, torch::Tensor gamma, torch::Tensor beta, float eps) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int group_size = C / num_groups;

    auto output = torch::empty_like(input);
    dim3 grid(num_groups, N);
    dim3 block(256);

    group_norm_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        gamma.const_data_ptr<float>(),
        beta.const_data_ptr<float>(),
        N, C, H, W,
        group_size, num_groups, eps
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