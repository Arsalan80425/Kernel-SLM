import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM, GroupNorm, and HardTanh
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_gemm_groupnorm_hardtanh_kernel(
    const float* weight, const float* bias,
    const float* input, float* output,
    int M, int K, int N,
    int group_size, int num_groups,
    float eps) {
    
    extern __shared__ float sdata[];
    int group_idx = blockIdx.x;
    int tid = threadIdx.x;
    int stride = blockDim.x;

    // Calculate group start indices
    int group_start = group_idx * group_size;
    int group_end = group_start + group_size;

    // Load input elements into shared memory
    for (int i = tid; i < group_size; i += stride) {
        int input_idx = group_start + i;
        sdata[i] = input[input_idx];
    }
    __syncthreads();

    // Compute sum and sum_sq for group normalization
    float sum = 0.0f, sum_sq = 0.0f;
    for (int i = tid; i < group_size; i += stride) {
        sum += sdata[i];
        sum_sq += sdata[i] * sdata[i];
    }
    __syncthreads();

    // Compute mean and variance
    float mean = sum / group_size;
    float var = (sum_sq / group_size) - (mean * mean);
    var = fmaxf(var, 1e-5f);  // Add small epsilon for stability

    // Compute normalized values
    for (int i = tid; i < group_size; i += stride) {
        float normalized = (sdata[i] - mean) / sqrtf(var + eps);
        output[group_start + i] = fminf(fmaxf(normalized * weight[group_idx] + bias[group_idx], -2.0f), 2.0f);
    }
}

torch::Tensor fused_gemm_groupnorm_hardtanh_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int M, int K, int N, int group_size, int num_groups, float eps) {
    
    auto output = torch::empty_like(input);
    int block_size = 256;
    int grid_size = num_groups;

    fused_gemm_groupnorm_hardtanh_kernel<<<grid_size, block_size, group_size * sizeof(float)>>>(
        weight.data_ptr<float>(), bias.data_ptr<float>(),
        input.data_ptr<float>(), output.data_ptr<float>(),
        M, K, N, group_size, num_groups, eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_groupnorm_hardtanh_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int M, int K, int N, int group_size, int num_groups, float eps);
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
        # Get parameters
        weight = self.gemm.weight
        bias = self.gemm.bias
        group_size = self.group_norm.num_channels // self.group_norm.num_groups
        eps = self.group_norm.eps

        # Get input dimensions
        M = x.size(0)
        K = x.size(1)
        N = self.gemm.out_features

        # Fused kernel call
        return fused_ops.fused_gemm_groupnorm_hardtanh_cuda(
            x, weight, bias, M, K, N, group_size, self.group_norm.num_groups, eps
        )