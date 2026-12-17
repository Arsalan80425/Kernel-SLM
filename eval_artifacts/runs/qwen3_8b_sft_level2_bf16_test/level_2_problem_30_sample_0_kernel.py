import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM, GroupNorm, and Hardtanh
source = """
#include <torch/extension.h>

__global__ void gemm_groupnorm_hardtanh_kernel(
    const float* A,
    const float* bias,
    const float* gamma,
    const float* beta,
    const float* weight,
    float* output,
    int batch_size,
    int in_features,
    int out_features,
    int num_groups,
    float hardtanh_min,
    float hardtanh_max,
    int group_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_features) return;

    int n = idx / out_features;
    int f = idx % out_features;

    // GEMM: x = A * weight^T + bias
    float sum = 0.0f;
    for (int i = 0; i < in_features; ++i) {
        sum += A[n * in_features + i] * weight[i * out_features + f];
    }
    sum += bias[f];

    // GroupNorm: normalize within groups
    int group_idx = f / group_size;
    int group_offset = group_idx * group_size;
    int m = n * num_groups * group_size + group_offset;
    int s = group_size;

    float mean = 0.0f, var = 0.0f;
    for (int i = 0; i < s; ++i) {
        mean += output[m + i];
    }
    mean /= s;

    for (int i = 0; i < s; ++i) {
        float diff = output[m + i] - mean;
        sum += diff * diff;
    }
    var = sum / s;
    var = fmaxf(1e-5f, var);

    // Apply GroupNorm and Hardtanh
    float normalized = (output[m + f] - mean) / sqrtf(var);
    normalized = fminf(fmaxf(normalized, hardtanh_min), hardtanh_max);
    normalized = (normalized * gamma[f] + beta[f]) * gamma[f] + beta[f];

    output[idx] = normalized;
}

torch::Tensor fused_op_cuda(
    torch::Tensor A,
    torch::Tensor bias,
    torch::Tensor gamma,
    torch::Tensor beta,
    torch::Tensor weight,
    int num_groups,
    float hardtanh_min,
    float hardtanh_max
) {
    auto output = torch::empty_like(A);
    int batch_size = A.size(0);
    int in_features = A.size(1);
    int out_features = weight.size(0);
    int group_size = out_features / num_groups;

    int total_elements = batch_size * out_features;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    gemm_groupnorm_hardtanh_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),
        bias.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_features,
        out_features,
        num_groups,
        hardtanh_min,
        hardtanh_max,
        group_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_op_cuda(
    torch::Tensor A,
    torch::Tensor bias,
    torch::Tensor gamma,
    torch::Tensor beta,
    torch::Tensor weight,
    int num_groups,
    float hardtanh_min,
    float hardtanh_max
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_op_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, hardtanh_min, hardtanh_max):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.group_norm = nn.GroupNorm(num_groups, out_features)
        self.hardtanh = nn.Hardtanh(min_val=hardtanh_min, max_val=hardtanh_max)

    def forward(self, x):
        return fused_ops.fused_op_cuda(
            x,
            self.group_norm.bias,
            self.group_norm.weight,
            self.group_norm.bias,
            self.gemm.weight,
            self.group_norm.num_groups,
            self.hardtanh.min_val,
            self.hardtanh.max_val
        )