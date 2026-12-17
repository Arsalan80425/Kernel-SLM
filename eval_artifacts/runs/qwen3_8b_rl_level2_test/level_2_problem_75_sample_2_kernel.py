import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused GEMM, GroupNorm, Min, and Bias kernel
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_gemm_groupnorm_min_bias_kernel(
    const float* weight, const float* bias, const float* input,
    float* output, int M, int K, int N, int group_size, 
    float eps, int num_groups, int C, int H, int W
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * H * W) return;

    int b = idx / (H * W);
    int hw = idx % (H * W);
    int h = hw / W;
    int w = hw % W;

    // Compute GEMM with bias
    float gemm_val = 0.0f;
    for (int k = 0; k < K; ++k) {
        gemm_val += input[b * K + k] * weight[k];
    }
    gemm_val += bias[b * N + h * W + w];

    // GroupNorm
    int group = (h / group_size) + (w / group_size) * H / group_size;
    int group_start = group * group_size;
    int group_end = group_start + group_size;
    float sum = 0.0f, sum_sq = 0.0f;

    for (int c = group_start; c < group_end; ++c) {
        sum += output[b * N * H * W + c * H * W + h * W + w];
        sum_sq += output[b * N * H * W + c * H * W + h * W + w] * output[b * N * H * W + c * H * W + h * W + w];
    }

    float mean = sum / group_size;
    float var = sum_sq / group_size - mean * mean;
    float inv_std = rsqrtf(var + eps);

    for (int c = group_start; c < group_end; ++c) {
        float val = (output[b * N * H * W + c * H * W + h * W + w] - mean) * inv_std;
        output[b * N * H * W + c * H * W + h * W + w] = val;
    }

    // Compute min
    float min_val = INFINITY;
    for (int c = group_start; c < group_end; ++c) {
        min_val = fminf(min_val, output[b * N * H * W + c * H * W + h * W + w]);
    }

    // Write result
    output[b * N * H * W + h * W + w] = min_val;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor weight, torch::Tensor bias, torch::Tensor input,
    float eps, int num_groups, int C, int H, int W
) {
    auto output = torch::empty({input.size(0), 1, H, W}, input.options());
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);

    int num_blocks = M * H * W;
    int threads_per_block = 256;
    int grid_size = (num_blocks + threads_per_block - 1) / threads_per_block;

    fused_gemm_groupnorm_min_bias_kernel<<<grid_size, threads_per_block>>>(
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        M, K, N, C,
        eps, num_groups, C, H, W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(
    torch::Tensor weight, torch::Tensor bias, torch::Tensor input,
    float eps, int num_groups, int C, int H, int W
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, bias_shape):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.group_norm = nn.GroupNorm(num_groups, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            self.gemm.weight, self.bias, x,
            self.group_norm.eps, self.group_norm.num_groups,
            self.gemm.out_features, x.size(2), x.size(3)
        )