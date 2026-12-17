import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused GEMM, BN, Scale, and Softmax
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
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
    v = warp_reduce_max((lane_id < num_warps) ? shm[lane_id] : -INFINITY);
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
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
    v = warp_reduce_sum((lane_id < num_warps) ? shm[lane_id] : 0.0f);
    return v;
}

__global__ void fused_gemm_bn_scale_softmax_kernel(
    const float* A, const float* B, const float* bias, const float* weight,
    const float* running_mean, const float* running_var, const float* scale,
    const float* epsilon, float* output, int M, int K, int N
) {
    extern __shared__ float sdata[];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int stride = blockDim.x;

    // Load A matrix rows
    int a_idx = row * K;
    for (int i = tid; i < K; i += stride) {
        sdata[i] = A[a_idx + i];
    }
    __syncthreads();

    // Compute GEMM with bias
    float sum = 0.0f;
    for (int i = tid; i < K; i += stride) {
        sum += sdata[i] * B[i * N];
    }
    sum += bias[row];
    sdata[K] = sum;
    __syncthreads();

    // Compute BN and scale
    float mean = running_mean[row];
    float var = running_var[row];
    float inv_std = rsqrtf(var + epsilon[row]);
    float scaled = (sdata[K] - mean) * inv_std * scale[row];

    // Softmax reduction
    float max_val = -INFINITY;
    for (int i = tid; i < N; i += stride) {
        max_val = fmaxf(max_val, scaled + i);
    }
    max_val = block_reduce_max(max_val);
    __syncthreads();

    float sum_exp = 0.0f;
    for (int i = tid; i < N; i += stride) {
        sum_exp += expf(scaled + i - max_val);
    }
    sum_exp = block_reduce_sum(sum_exp);
    __syncthreads();

    // Compute final softmax
    for (int i = tid; i < N; i += stride) {
        output[row * N + i] = expf(scaled + i - max_val) / sum_exp;
    }
}

torch::Tensor fused_gemm_bn_scale_softmax_cuda(
    torch::Tensor A, torch::Tensor B, torch::Tensor bias, torch::Tensor weight,
    torch::Tensor running_mean, torch::Tensor running_var, torch::Tensor scale,
    torch::Tensor epsilon
) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);

    auto output = torch::empty({M, N}, A.options());

    int block_size = 256;
    dim3 grid(M);
    dim3 block(block_size);
    size_t shared_mem = (block_size + N) * sizeof(float);

    fused_gemm_bn_scale_softmax_kernel<<<grid, block, shared_mem>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        bias.data_ptr<float>(),
        weight.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        scale.data_ptr<float>(),
        epsilon.data_ptr<float>(),
        output.data_ptr<float>(),
        M, K, N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_bn_scale_softmax_cuda(
    torch::Tensor A, torch::Tensor B, torch::Tensor bias, torch::Tensor weight,
    torch::Tensor running_mean, torch::Tensor running_var, torch::Tensor scale,
    torch::Tensor epsilon
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_bn_scale_softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bn_eps=1e-5, bn_momentum=0.1, scale_shape=(1,)):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.bn = nn.BatchNorm1d(out_features, eps=bn_eps, momentum=bn_momentum)
        self.scale = nn.Parameter(torch.ones(scale_shape))
        self.softmax = nn.Softmax(dim=1)  # Maintain submodule name

    def forward(self, x):
        return fused_ops.fused_gemm_bn_scale_softmax_cuda(
            self.gemm.weight, self.gemm.bias, self.gemm.weight, self.gemm.weight,
            self.bn.running_mean, self.bn.running_var, self.scale,
            self.bn.eps
        )