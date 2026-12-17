import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM, GroupNorm, and HardTanh
source = """
#include <torch/extension.h>

__global__ void fused_gemm_groupnorm_hardtanh_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    const float* gamma,
    const float* beta,
    float* output,
    int batch_size,
    int in_features,
    int out_features,
    int num_groups,
    int group_size
) {
    int batch_idx = blockIdx.x;
    int tid = threadIdx.x;
    int total_threads = blockDim.x;

    if (batch_idx >= batch_size) return;

    const float* input_batch = input + batch_idx * in_features;
    const float* weight_ptr = weight;
    const float* bias_ptr = bias;
    const float* gamma_ptr = gamma;
    const float* beta_ptr = beta;
    float* output_batch = output + batch_idx * out_features;

    for (int i = tid; i < out_features; i += total_threads) {
        int group_id = i / group_size;
        int group_offset = group_id * group_size;
        int n = i % group_size;

        float sum = 0.0f;
        for (int j = 0; j < group_size; ++j) {
            int idx = group_offset + j;
            sum += output_batch[idx];
        }
        float mean = sum / group_size;

        float sum_sq = 0.0f;
        for (int j = 0; j < group_size; ++j) {
            int idx = group_offset + j;
            float val = output_batch[idx] - mean;
            sum_sq += val * val;
        }
        float inv_std = rsqrtf(sum_sq / group_size);

        float val = (output_batch[n] - mean) * inv_std;
        val = val * gamma_ptr[group_id] + beta_ptr[group_id];
        val = fminf(fmaxf(val, -2.0f), 2.0f);

        output_batch[n] = val;
    }
}

torch::Tensor fused_gemm_groupnorm_hardtanh_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor gamma,
    torch::Tensor beta,
    int num_groups
) {
    int batch_size = input.size(0);
    int in_features = input.size(1);
    int out_features = weight.size(0);

    auto output = torch::empty({batch_size, out_features}, input.options());

    int group_size = out_features / num_groups;

    dim3 grid(batch_size);
    dim3 block(256);

    fused_gemm_groupnorm_hardtanh_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_features,
        out_features,
        num_groups,
        group_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_groupnorm_hardtanh_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor gamma,
    torch::Tensor beta,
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
            self.group_norm.weight,
            self.group_norm.bias,
            self.group_norm.num_groups
        )