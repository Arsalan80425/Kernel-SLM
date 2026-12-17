import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for GroupNorm
source = """
#include <torch/extension.h>
#include <cuda_fp16.h>

__global__ void group_norm_kernel(const float* input, float* output, const float* weight, const float* bias, 
                                  int N, int C, int H, int W, int num_groups, float eps, int group_size) {
    int group_idx = blockIdx.x;
    int n = group_idx / (num_groups * H * W);
    int remainder = group_idx % (num_groups * H * W);
    int group_in_hw = remainder / H;
    int h = (remainder % H) * W;
    int w = h % W;
    h /= W;

    int c_start = (group_in_hw / W) * group_size;
    int c_end = c_start + group_size;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int c = c_start; c < c_end; ++c) {
        int idx = n * C * H * W + c * H * W + h * W + w;
        sum += input[idx];
        sum_sq += input[idx] * input[idx];
    }

    float mean = sum / group_size;
    float var = (sum_sq / group_size) - (mean * mean);
    float inv_std = rsqrtf(var + eps);

    for (int c = c_start; c < c_end; ++c) {
        int idx = n * C * H * W + c * H * W + h * W + w;
        float val = (input[idx] - mean) * inv_std;
        val = val * weight[c] + bias[c];
        output[idx] = val;
    }
}

torch::Tensor group_norm_cuda(torch::Tensor input, int num_groups, torch::Tensor weight, torch::Tensor bias, float eps) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int group_size = C / num_groups;

    auto output = torch::empty_like(input);
    int num_blocks = N * H * W * num_groups;

    group_norm_kernel<<<num_blocks, 1>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        N, C, H, W, num_groups, eps, group_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor group_norm_cuda(torch::Tensor input, int num_groups, torch::Tensor weight, torch::Tensor bias, float eps);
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
        return group_norm_cuda.group_norm_cuda(x, self.gn.num_groups, self.gn.weight, self.gn.bias, self.gn.eps)