import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM, scaling, and batch norm
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    const int num_warps = blockDim.x / WARP_SIZE;
    val = warp_reduce_sum(val);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = val;
    }
    __syncthreads();
    if (warp_id == 0) {
        val = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
        val = warp_reduce_sum(val);
    }
    return val;
}

__global__ void fused_gemm_bn_kernel(
    const float* __restrict__ weight, const float* __restrict__ bias,
    const float* __restrict__ x, const float* __restrict__ scale,
    float* __restrict__ out, float eps, float momentum, float* running_mean,
    float* running_var, int M, int K, int N
) {
    const int batch_idx = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;

    const float* x_base = x + batch_idx * K;
    float* out_base = out + batch_idx * N;

    // First pass: compute sum and sum_sq for all N elements
    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int i = tid; i < N; i += blockDim.x) {
        float val = 0.0f;
        for (int k = 0; k < K; k++) {
            val += x_base[k * N + i] * weight[k * N + i];
        }
        val += bias[i];
        val *= scale[i];

        sum += val;
        sum_sq += val * val;
    }

    // Block-wide reduction for sum and sum_sq
    sum = block_reduce_sum(sum);
    sum_sq = block_reduce_sum(sum_sq);

    // Compute mean, variance, and update running stats
    const float mean = sum / N;
    const float variance = (sum_sq / N) - (mean * mean);
    const float inv_std = rsqrtf(variance + eps);

    // Second pass: normalize and apply affine transformation
    for (int i = tid; i < N; i += blockDim.x) {
        float val = 0.0f;
        for (int k = 0; k < K; k++) {
            val += x_base[k * N + i] * weight[k * N + i];
        }
        val += bias[i];
        val *= scale[i];

        val = (val - mean) * inv_std;

        // Apply affine transformation
        val = val * running_var[i] + running_mean[i];
        val = val * 0.0001f + 0.9999f * val;
        out_base[i] = val;
    }
}

torch::Tensor fused_gemm_bn_cuda(
    torch::Tensor x, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor scale, torch::Tensor running_mean, torch::Tensor running_var,
    float eps, float momentum
) {
    const int M = x.size(0);
    const int K = x.size(1);
    const int N = weight.size(0);

    auto out = torch::empty({M, N}, x.options());

    const dim3 grid(M);
    const dim3 block(256);

    fused_gemm_bn_kernel<<<grid, block>>>(
        weight.data_ptr<float>(), bias.data_ptr<float>(),
        x.data_ptr<float>(), scale.data_ptr<float>(),
        out.data_ptr<float>(), eps, momentum,
        running_mean.data_ptr<float>(), running_var.data_ptr<float>(),
        M, K, N
    );

    return out;
}
"""

cpp_src = """
torch::Tensor fused_gemm_bn_cuda(
    torch::Tensor x, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor scale, torch::Tensor running_mean, torch::Tensor running_var,
    float eps, float momentum
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_bn_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scale_shape, eps=1e-5, momentum=0.1):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.scale = nn.Parameter(torch.randn(scale_shape))
        self.bn = nn.BatchNorm1d(out_features, eps=eps, momentum=momentum)

    def forward(self, x):
        return fused_ops.fused_gemm_bn_cuda(
            x, self.gemm.weight, self.gemm.bias,
            self.scale, self.bn.running_mean, self.bn.running_var,
            self.bn.eps, self.bn.momentum
        )