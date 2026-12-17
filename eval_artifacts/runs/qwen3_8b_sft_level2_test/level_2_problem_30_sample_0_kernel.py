import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused GEMM, GroupNorm, and HardTanh
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_gemm_groupnorm_hardtanh_kernel(
    const float* weight, const float* bias,
    const float* x, float* output,
    const float* running_mean, const float* running_var,
    float eps, float min_val, float max_val,
    int in_features, int out_features, int num_groups,
    int batch_size, int group_size
) {
    int batch_idx = blockIdx.x / num_groups;
    int group_idx = blockIdx.x % num_groups;
    int start = batch_idx * num_groups * group_size + group_idx * group_size;
    int num_elements = group_size;

    if (batch_idx >= batch_size || group_idx >= num_groups) return;

    float sum_x = 0.0f, sum_x2 = 0.0f;
    for (int i = threadIdx.x; i < num_elements; i += blockDim.x) {
        int idx = start + i;
        float val = x[idx];
        sum_x += val;
        sum_x2 += val * val;
    }
    __shared__ float s_sum_x, s_sum_x2;
    __syncthreads();

    s_sum_x = sum_x;
    s_sum_x2 = sum_x2;
    __syncthreads();

    float mean = s_sum_x / num_elements;
    float variance = (s_sum_x2 / num_elements) - (mean * mean);
    float inv_std = rsqrtf(variance + eps);

    for (int i = threadIdx.x; i < num_elements; i += blockDim.x) {
        int idx = start + i;
        float val = (x[idx] - mean) * inv_std;
        val = val * weight[group_idx * group_size + i] + bias[group_idx * group_size + i];
        val = fmaxf(min_val, fminf(val, max_val));
        output[idx] = val;
    }
}

torch::Tensor fused_gemm_groupnorm_hardtanh_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float eps,
    float min_val,
    float max_val,
    int in_features,
    int out_features,
    int num_groups
) {
    int batch_size = x.size(0);
    int group_size = out_features / num_groups;

    auto output = torch::empty_like(x);
    dim3 block(256);
    dim3 grid(batch_size * num_groups);

    fused_gemm_groupnorm_hardtanh_kernel<<<grid, block>>>(
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        x.data_ptr<float>(),
        output.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        eps,
        min_val,
        max_val,
        in_features,
        out_features,
        num_groups,
        batch_size,
        group_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_groupnorm_hardtanh_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float eps,
    float min_val,
    float max_val,
    int in_features,
    int out_features,
    int num_groups
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_groupnorm_hardtanh_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, hardtanh_min, hardtanh_max):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.group_norm = nn.GroupNorm(num_groups, out_features)
        self.hardtanh = nn.Hardtanh(min_val=hardtanh_min, max_val=hardtanh_max)

    def forward(self, x):
        return fused_ops.fused_gemm_groupnorm_hardtanh_cuda(
            x,
            self.gemm.weight,
            self.gemm.bias,
            self.group_norm.running_mean,
            self.group_norm.running_var,
            self.group_norm.eps,
            self.hardtanh.min_val,
            self.hardtanh.max_val,
            self.gemm.in_features,
            self.gemm.out_features,
            self.group_norm.num_groups
        )