import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for GroupNorm
source = """
#include <torch/extension.h>

__global__ void group_norm_kernel(const float* input, float* output, const float* gamma, const float* beta, 
                                  int N, int C, int H, int W, int G, int C_per_G, int H_W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * G * H_W) return;

    int n = idx / (G * H_W);
    int g = (idx / H_W) % G;
    int hw = idx % H_W;

    int c_start = g * C_per_G;
    int c_end = c_start + C_per_G;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int c = c_start; c < c_end; ++c) {
        int input_idx = n * C * H * W + c * H * W + hw;
        float val = input[input_idx];
        sum += val;
        sum_sq += val * val;
    }

    float mean = sum / C_per_G;
    float var = sum_sq / C_per_G - mean * mean;
    float inv_std = rsqrtf(var + 1e-5);

    for (int c = c_start; c < c_end; ++c) {
        int input_idx = n * C * H * W + c * H * W + hw;
        float val = input[input_idx];
        float normalized = (val - mean) * inv_std;
        float gamma_val = gamma[g * C_per_G + (c - c_start)];
        float beta_val = beta[g * C_per_G + (c - c_start)];
        output[input_idx] = normalized * gamma_val + beta_val;
    }
}

torch::Tensor group_norm_cuda(torch::Tensor input, int num_groups, torch::Tensor gamma, torch::Tensor beta) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int G = num_groups;
    int C_per_G = C / G;
    int H_W = H * W;

    auto output = torch::empty_like(input);
    int total_blocks = N * G * H_W;
    int block_size = 256;
    int grid_size = (total_blocks + block_size - 1) / block_size;

    group_norm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        N, C, H, W, G, C_per_G, H_W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor group_norm_cuda(torch::Tensor input, int num_groups, torch::Tensor gamma, torch::Tensor beta);
"""

# Load the CUDA extension
group_norm_cuda = load_inline(
    name='group_norm_cuda',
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
        return group_norm_cuda.group_norm_cuda(x, self.gn.num_groups, self.gn.weight, self.gn.bias)