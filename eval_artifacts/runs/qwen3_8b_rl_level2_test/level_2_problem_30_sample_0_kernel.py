import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused GEMM + GroupNorm + Hardtanh CUDA kernel
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void fused_gemm_group_norm_hardtanh_kernel(
    const float* A, const float* B, float* C,
    const float* gamma, const float* beta,
    float eps, float min_val, float max_val,
    int M, int K, int N, int group_size
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    // GEMM: row x K * K x N -> row x N
    extern __shared__ float sdata[];
    float* shared = sdata;

    // Load row of A
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        shared[i] = A[row * K + i];
    }
    __syncthreads();

    // Warp-level GEMM
    float partial_sum = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        partial_sum += shared[i] * B[i * N];
    }
    partial_sum = warp_reduce_sum(partial_sum);
    __syncthreads();

    if (threadIdx.x == 0) {
        C[row * N] = partial_sum;
    }

    // GroupNorm: N x group_size
    extern __shared__ float group_shared[];
    float* group_sum = group_shared;
    float* group_sq_sum = group_shared + blockDim.y;

    // Load C for current row
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        group_sum[i] = C[row * N + i];
        group_sq_sum[i] = C[row * N + i] * C[row * N + i];
    }
    __syncthreads();

    // Warp-level sum reduction
    float sum = warp_reduce_sum(group_sum[threadIdx.x]);
    float sq_sum = warp_reduce_sum(group_sq_sum[threadIdx.x]);

    // Block-level sum reduction
    __shared__ float block_sum[32], block_sq_sum[32];
    block_sum[threadIdx.x] = sum;
    block_sq_sum[threadIdx.x] = sq_sum;
    __syncthreads();

    for (int mask = 16; mask > 0; mask >>= 1) {
        sum += __shfl_xor_sync(0xffffffff, sum, mask);
        sq_sum += __shfl_xor_sync(0xffffffff, sq_sum, mask);
    }

    if (threadIdx.x == 0) {
        float mean = sum / N;
        float var = (sq_sum / N) - (mean * mean);
        group_norm_params->gamma[group_idx] = gamma[group_idx];
        group_norm_params->beta[group_idx] = beta[group_idx];
        group_norm_params->eps[group_idx] = eps;
        group_norm_params->min_val[group_idx] = min_val;
        group_norm_params->max_val[group_idx] = max_val;
    }

    // Load normalization parameters
    const float* gamma = group_norm_params->gamma.data_ptr<float>();
    const float* beta = group_norm_params->beta.data_ptr<float>();
    float eps = group_norm_params->eps[group_idx];
    float min_val = group_norm_params->min_val[group_idx];
    float max_val = group_norm_params->max_val[group_idx];

    // Apply normalization and clamp
    for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
        float inv_std = rsqrtf(var + eps);
        float normalized = (group_sum[i] - mean) * inv_std;
        C[row * N + i] = fminf(fmaxf(normalized * gamma[i] + beta[i], min_val), max_val);
    }
}

__global__ void group_norm_init_kernel(
    const float* gamma, const float* beta,
    float* eps, float* min_val, float* max_val,
    int num_groups
) {
    int group_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (group_idx >= num_groups) return;
    eps[group_idx] = 1e-5f;
    min_val[group_idx] = -2.0f;
    max_val[group_idx] = 2.0f;
}

torch::Tensor group_norm_init_cuda(
    torch::Tensor gamma, torch::Tensor beta,
    int num_groups
) {
    auto eps = torch::empty(num_groups, beta.options());
    auto min_val = torch::empty(num_groups, beta.options());
    auto max_val = torch::empty(num_groups, beta.options());
    
    const int block_size = 256;
    int num_blocks = (num_groups + block_size - 1) / block_size;
    
    group_norm_init_kernel<<<num_blocks, block_size>>>(
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        eps.data_ptr<float>(),
        min_val.data_ptr<float>(),
        max_val.data_ptr<float>(),
        num_groups
    );
    
    return eps;
}
"""

cpp_src = """
torch::Tensor fused_gemm_group_norm_hardtanh_cuda(
    torch::Tensor A, torch::Tensor B,
    torch::Tensor gamma, torch::Tensor beta,
    float eps, float min_val, float max_val,
    int M, int K, int N, int group_size
);

torch::Tensor group_norm_init_cuda(
    torch::Tensor gamma, torch::Tensor beta,
    int num_groups
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_group_norm_hardtanh_cuda', 'group_norm_init_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, hardtanh_min, hardtanh_max):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.group_norm = nn.GroupNorm(num_groups, out_features)
        self.hardtanh = nn.Hardtanh(min_val=hardtanh_min, max_val=hardtanh_max)

    def forward(self, x):
        return fused_ops.fused_gemm_group_norm_hardtanh_cuda(
            self.gemm.weight, self.gemm.bias,
            self.group_norm.weight, self.group_norm.bias,
            self.group_norm.eps, self.hardtanh.min_val, self.hardtanh.max_val,
            x.size(0), self.gemm.weight.size(0), self.gemm.weight.size(1), self.group_norm.num_groups
        )