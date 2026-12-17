import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused matmul, dropout, and softmax CUDA kernel
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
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
    for (int mask = 16; mask > 0; mask >>= 1) {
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

__global__ void fused_matmul_dropout_softmax_kernel(
    const float* weight, const float* bias,
    const float* input, float* output,
    float dropout_p, int B, int M, int K
) {
    const int batch_idx = blockIdx.x;
    const int feature_idx = threadIdx.x;

    if (batch_idx >= B || feature_idx >= M) return;

    // Compute matmul
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += input[batch_idx * K + k] * weight[k * M + feature_idx];
    }
    sum += bias[feature_idx];

    // Apply dropout
    const float inv_dropout = 1.0f / (1.0f - dropout_p);
    if (curand_uniform(&prng) > dropout_p) {
        sum *= inv_dropout;
    } else {
        sum = 0.0f;
    }

    // Compute softmax
    const float max_val = block_reduce_max(sum);
    const float sum_exp = block_reduce_sum(expf(sum - max_val));
    output[batch_idx * M + feature_idx] = expf(sum - max_val) / sum_exp;
}

torch::Tensor fused_matmul_dropout_softmax_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float dropout_p
) {
    const int B = input.size(0);
    const int M = weight.size(0);
    const int K = input.size(1);

    auto output = torch::empty({B, M}, input.options());

    const dim3 grid(B);
    const dim3 block(M);

    fused_matmul_dropout_softmax_kernel<<<grid, block>>>(
        weight.data_ptr<float>(), bias.data_ptr<float>(),
        input.data_ptr<float>(), output.data_ptr<float>(),
        dropout_p, B, M, K
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_matmul_dropout_softmax_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float dropout_p);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_matmul_dropout_softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, dropout_p):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, x):
        return fused_ops.fused_matmul_dropout_softmax_cuda(
            x, self.matmul.weight, self.matmul.bias, self.dropout.p
        )