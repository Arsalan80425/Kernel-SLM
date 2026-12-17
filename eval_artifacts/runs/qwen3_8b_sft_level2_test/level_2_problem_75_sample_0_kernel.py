import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM, GroupNorm, Min, and Bias
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_gemm_groupnorm_min_bias_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int in_features,
    int out_features,
    int num_groups,
    int group_size,
    float eps
) {
    int batch_idx = blockIdx.x;
    int group_idx = threadIdx.x;
    int group_offset = group_idx * group_size;
    int group_elements = group_size;

    float sum = 0.0f, sum_sq = 0.0f;
    for (int i = group_offset; i < group_offset + group_elements; i++) {
        float val = input[batch_idx * out_features + i];
        sum += val;
        sum_sq += val * val;
    }

    float mean = sum / group_elements;
    float var = sum_sq / group_elements - mean * mean;
    float inv_std = rsqrtf(var + eps);

    float min_val = INFINITY;
    for (int i = group_offset; i < group_offset + group_elements; i++) {
        float val = input[batch_idx * out_features + i];
        val = (val - mean) * inv_std;
        val = fminf(val, min_val);
        min_val = fminf(val, min_val);
    }

    for (int i = group_offset; i < group_offset + group_elements; i++) {
        float val = input[batch_idx * out_features + i];
        val = (val - mean) * inv_std;
        val = fminf(val, min_val);
        val += bias[group_idx];
        output[batch_idx * out_features + i] = val;
    }
}

torch::Tensor fused_gemm_groupnorm_min_bias_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int num_groups,
    float eps
) {
    int batch_size = input.size(0);
    int in_features = input.size(1);
    int out_features = weight.size(0);
    int group_size = out_features / num_groups;

    torch::Tensor output = torch::empty_like(input);

    dim3 grid(batch_size);
    dim3 block(num_groups);

    fused_gemm_groupnorm_min_bias_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_features,
        out_features,
        num_groups,
        group_size,
        eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_groupnorm_min_bias_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int num_groups,
    float eps
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_groupnorm_min_bias_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, bias_shape):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.group_norm = nn.GroupNorm(num_groups, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return fused_ops.fused_gemm_groupnorm_min_bias_cuda(
            x,
            self.gemm.weight,
            self.bias,
            self.group_norm.num_groups,
            self.group_norm.eps
        )