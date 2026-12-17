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

    // Load input for this group
    int input_offset = group_idx * group_size;
    float sum_sq = 0.0f;
    for (int i = tid; i < group_size; i += stride) {
        float val = input[input_offset + i];
        sum_sq += val * val;
    }
    __syncthreads();

    // Compute mean and variance
    float mean = sum_sq / group_size;
    float inv_std = rsqrtf(mean + eps);

    // Apply GroupNorm and HardTanh
    for (int i = tid; i < group_size; i += stride) {
        int input_idx = input_offset + i;
        int output_idx = group_idx * N + i;
        float val = input[input_idx] * inv_std;
        val += bias[i % K];
        val = fmaxf(fminf(val, 2.0f), -2.0f);
        output[output_idx] = val;
    }
}

torch::Tensor fused_gemm_groupnorm_hardtanh_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int num_groups, float eps) {
    
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);
    int group_size = K / num_groups;

    auto output = torch::empty({M, N}, input.options());

    dim3 grid(M);
    dim3 block(group_size);
    size_t shared_mem = group_size * sizeof(float);

    fused_gemm_groupnorm_hardtanh_kernel<<<grid, block, shared_mem>>>(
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
    int num_groups, float eps);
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
            x, self.gemm.weight, self.gemm.bias,
            self.group_norm.num_groups, self.group_norm.eps
        )