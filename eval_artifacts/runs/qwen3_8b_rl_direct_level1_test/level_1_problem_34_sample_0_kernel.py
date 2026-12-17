import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused InstanceNorm2d
source = """
#include <torch/extension.h>

__global__ void instance_norm_kernel(const float* input, float* output, const float* gamma, const float* beta, float eps, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H * W) return;

    int n = idx / (C * H * W);
    int c = (idx / (H * W)) % C;
    int h = (idx / W) % H;
    int w = idx % W;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int i = 0; i < H * W; ++i) {
        int hw_idx = h * W + w;
        int hw_idx_i = (i / W) * W + (i % W);
        float val = input[n * C * H * W + c * H * W + hw_idx_i];
        sum += val;
        sum_sq += val * val;
    }

    float mean = sum / (H * W);
    float var = (sum_sq / (H * W)) - (mean * mean);
    float inv_std = rsqrtf(var + eps);

    for (int i = 0; i < H * W; ++i) {
        int hw_idx = h * W + w;
        int hw_idx_i = (i / W) * W + (i % W);
        float val = input[n * C * H * W + c * H * W + hw_idx_i];
        float normalized = (val - mean) * inv_std;
        output[n * C * H * W + c * H * W + hw_idx_i] = normalized * gamma[c] + beta[c];
    }
}

torch::Tensor instance_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, float eps) {
    auto output = torch::empty_like(input);
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int total_elements = N * C * H * W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    instance_norm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        eps,
        N, C, H, W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor instance_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, float eps);
"""

# Load the CUDA extension
instance_norm_extension = load_inline(
    name='instance_norm_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['instance_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_features: int):
        super().__init__()
        self.inorm = nn.InstanceNorm2d(num_features=num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gamma = self.inorm.weight
        beta = self.inorm.bias
        eps = self.inorm.eps
        return instance_norm_extension.instance_norm_cuda(x, gamma, beta, eps)