import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused kernels for GEMM, BN, Scale, and Softmax
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, mask));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_max(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_max(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = (lane_id < num_warps) ? shm[lane_id] : -INFINITY;
    v = warp_reduce_max(v);
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_sum(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    v = warp_reduce_sum(v);
    return v;
}

__global__ void fused_gemm_bn_scale_kernel(const float* A, const float* B, float* C, const float* gamma, const float* beta, float* running_mean, float* running_var, float eps, int M, int K, int N) {
    extern __shared__ float sdata[];
    int row = blockIdx.x;
    int tid = threadIdx.x;

    // Load B^T row
    float* B_row = sdata + tid * K;
    for (int i = tid; i < K; i += blockDim.x) {
        B_row[i] = B[i * N + row];
    }
    __syncthreads();

    // Compute GEMM and sum reduction
    float sum = 0.0f;
    for (int i = tid; i < K; i += blockDim.x) {
        for (int j = 0; j < blockDim.x; j++) {
            int idx = i * N + j;
            if (idx < K * N) {
                sum += A[idx] * B_row[j];
            }
        }
    }
    sum = block_reduce_sum(sum);

    // Compute max and sum for softmax
    float max_val = -INFINITY;
    for (int i = tid; i < K; i += blockDim.x) {
        for (int j = 0; j < blockDim.x; j++) {
            int idx = i * N + j;
            if (idx < K * N) {
                max_val = fmaxf(max_val, A[idx] * B_row[j]);
            }
        }
    }
    max_val = block_reduce_max(max_val);

    // Compute final sum and apply softmax
    float final_sum = 0.0f;
    for (int i = tid; i < K; i += blockDim.x) {
        for (int j = 0; j < blockDim.x; j++) {
            int idx = i * N + j;
            if (idx < K * N) {
                final_sum += expf(A[idx] * B_row[j] - max_val);
            }
        }
    }
    final_sum = block_reduce_sum(final_sum);

    // Apply BN and scale
    float inv_std = rsqrtf(running_var[row] + eps);
    float val = (sum * inv_std * gamma[row] + beta[row]) * final_sum;

    // Write result
    C[row * N + tid] = val;
}

torch::Tensor fused_gemm_bn_scale_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor gamma, torch::Tensor beta, torch::Tensor running_mean, torch::Tensor running_var, float eps) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);
    auto C = torch::empty({M, N}, A.options());

    int block_size = 256;
    dim3 grid(M);
    dim3 block(block_size);
    size_t shared_mem = block_size * K * sizeof(float);

    fused_gemm_bn_scale_kernel<<<grid, block, shared_mem>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        eps,
        M, K, N
    );

    return C;
}
"""

cpp_src = """
torch::Tensor fused_gemm_bn_scale_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor gamma, torch::Tensor beta, torch::Tensor running_mean, torch::Tensor running_var, float eps);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_bn_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bn_eps=1e-5, bn_momentum=0.1, scale_shape=(1,)):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.bn = nn.BatchNorm1d(out_features, eps=bn_eps, momentum=bn_momentum)
        self.scale = nn.Parameter(torch.ones(scale_shape))
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        return fused_ops.fused_gemm_bn_scale_cuda(
            x,
            self.gemm.weight,
            self.scale,
            self.bn.bias,
            self.bn.running_mean,
            self.bn.running_var,
            self.bn.eps
        )