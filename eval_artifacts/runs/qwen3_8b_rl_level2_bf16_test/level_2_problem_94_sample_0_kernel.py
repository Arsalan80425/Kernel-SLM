import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernels for fused operations
source = """
#include <torch/extension.h>
#include <cmath>

__global__ void fused_bias_hardtanh_kernel(const float* input, const float* bias, float* output, int num_elements, float min_val, float max_val, int bias_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx] + bias[idx % bias_size];
        val = fmaxf(fminf(val, max_val), min_val);
        output[idx] = val;
    }
}

__global__ void fused_mish_kernel(const float* input, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        float sp = x * tanhf(softplus(x));
        output[idx] = x * tanhf(sp);
    }
}

__global__ void groupnorm_kernel(const float* input, float* output, const float* gamma, const float* beta, int num_groups, int group_size, float eps, int batch_size) {
    int n = blockIdx.x;
    int g = blockIdx.y;
    int c = threadIdx.x;
    int stride = group_size * num_groups;
    int group_start = n * stride + g * group_size;
    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int i = c; i < group_size; i += blockDim.x) {
        float val = input[group_start + i];
        sum += val;
        sum_sq += val * val;
    }
    float mean = sum / group_size;
    float variance = (sum_sq / group_size) - (mean * mean);
    float inv_std = rsqrtf(variance + eps);
    for (int i = c; i < group_size; i += blockDim.x) {
        float normalized = (input[group_start + i] - mean) * inv_std;
        output[group_start + i] = normalized * gamma[g] + beta[g];
    }
}

torch::Tensor fused_bias_hardtanh_cuda(torch::Tensor input, torch::Tensor bias, float min_val, float max_val) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    int bias_size = bias.size(0);
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_bias_hardtanh_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements,
        min_val,
        max_val,
        bias_size
    );
    return output;
}

torch::Tensor fused_mish_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_mish_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements
    );
    return output;
}

torch::Tensor groupnorm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, int num_groups, float eps) {
    int batch_size = input.size(0);
    int group_size = input.size(1) / num_groups;
    auto output = torch::empty_like(input);
    const int block_size = 256;
    dim3 grid(batch_size, num_groups);
    groupnorm_kernel<<<grid, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        num_groups,
        group_size,
        eps,
        batch_size
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_bias_hardtanh_cuda(torch::Tensor input, torch::Tensor bias, float min_val, float max_val);
torch::Tensor fused_mish_cuda(torch::Tensor input);
torch::Tensor groupnorm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, int num_groups, float eps);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_bias_hardtanh_cuda', 'fused_mish_cuda', 'groupnorm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape, num_groups):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.hardtanh = nn.Hardtanh()
        self.mish = nn.Mish()
        self.groupnorm = nn.GroupNorm(num_groups=num_groups, num_channels=out_features)

    def forward(self, x):
        x = fused_ops.fused_bias_hardtanh_cuda(x, self.bias, self.hardtanh.min_val, self.hardtanh.max_val)
        x = fused_ops.fused_mish_cuda(x)
        x = fused_ops.groupnorm_cuda(x, self.groupnorm.weight, self.groupnorm.bias, self.groupnorm.num_groups, self.groupnorm.eps)
        return x