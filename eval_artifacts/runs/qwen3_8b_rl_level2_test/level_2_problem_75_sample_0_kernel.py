import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused GEMM, GroupNorm, Min, and Bias
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_min_add_kernel(const float* input, const float* bias, float* output, 
                                    int C, int H, int W, int N, int G) {
    int n = blockIdx.x / G;
    int g = blockIdx.x % G;
    int c_start = g * C / G;
    int c_end = (g + 1) * C / G;
    int h = blockIdx.y;
    int w = blockIdx.z;

    float min_val = INFINITY;
    for (int c = c_start; c < c_end; ++c) {
        int idx = n * C * H * W + c * H * W + h * W + w;
        min_val = fminf(min_val, input[idx]);
    }

    float mean = 0.0f;
    float variance = 0.0f;
    for (int c = c_start; c < c_end; ++c) {
        int idx = n * C * H * W + c * H * W + h * W + w;
        float val = (input[idx] - min_val) * bias[idx];
        mean += val;
        variance += val * val;
    }

    int num_channels = c_end - c_start;
    mean /= num_channels;
    variance = variance / num_channels - mean * mean;
    float inv_std = rsqrtf(variance + 1e-5f);

    for (int c = c_start; c < c_end; ++c) {
        int idx = n * C * H * W + c * H * W + h * W + w;
        output[idx] = (input[idx] - min_val) * bias[idx] * inv_std;
    }
}

torch::Tensor fused_gemm_groupnorm_min_add_cuda(torch::Tensor x, torch::Tensor weight, 
                                               torch::Tensor bias, int num_groups) {
    int B = x.size(0);
    int C = x.size(1);
    int H = x.size(2);
    int W = x.size(3);

    auto output = torch::empty_like(x);
    int grid_size = B * num_groups;
    dim3 block(16, 16, 16);
    fused_min_add_kernel<<<grid_size, block>>>(
        x.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        C, H, W, B, num_groups
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_groupnorm_min_add_cuda(torch::Tensor x, torch::Tensor weight, 
                                               torch::Tensor bias, int num_groups);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_groupnorm_min_add_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, bias_shape):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.group_norm = nn.GroupNorm(num_groups, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = self.gemm(x)
        x = fused_ops.fused_gemm_groupnorm_min_add_cuda(x, self.gemm.weight, self.bias, self.group_norm.num_groups)
        return x