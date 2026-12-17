import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused matmul, dropout, and softmax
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
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    v = warp_reduce_max(v);

    if (lane == 0) {
        shared[wid] = v;
    }
    __syncthreads();

    v = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : -INFINITY;
    v = warp_reduce_max(v);
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    v = warp_reduce_sum(v);

    if (lane == 0) {
        shared[wid] = v;
    }
    __syncthreads();

    v = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0.0f;
    v = warp_reduce_sum(v);
    return v;
}

__global__ void fused_matmul_dropout_softmax_kernel(
    const float* weight, const float* bias,
    const float* input, float* output,
    int B, int N, int M, float dropout_p
) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= B) return;

    const float* row_input = input + batch_idx * N;
    const float* row_weight = weight + batch_idx * M * N;
    const float* row_bias = bias + batch_idx * M;

    // Compute linear (matmul + bias)
    float* output_row = output + batch_idx * M;
    for (int i = threadIdx.x; i < M; i += blockDim.x) {
        float val = 0.0f;
        for (int k = 0; k < N; ++k) {
            val += row_input[k] * row_weight[i * N + k];
        }
        val += row_bias[i];
        output_row[i] = val;
    }
    __syncthreads();

    // Apply dropout
    float* output_row_drop = output + batch_idx * M;
    for (int i = threadIdx.x; i < M; i += blockDim.x) {
        output_row_drop[i] = (rand() / (float)RAND_MAX < dropout_p) ? 0.0f : output_row_drop[i];
    }
    __syncthreads();

    // Compute max and sum for softmax
    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < M; i += blockDim.x) {
        max_val = fmaxf(max_val, output_row_drop[i]);
    }
    max_val = block_reduce_max(max_val);

    float sum = 0.0f;
    for (int i = threadIdx.x; i < M; i += blockDim.x) {
        sum += expf(output_row_drop[i] - max_val);
    }
    sum = block_reduce_sum(sum);

    // Compute softmax
    for (int i = threadIdx.x; i < M; i += blockDim.x) {
        output_row_drop[i] = expf(output_row_drop[i] - max_val) / sum;
    }
}

torch::Tensor fused_matmul_dropout_softmax_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int B,
    int N,
    int M,
    float dropout_p
) {
    auto output = torch::empty({B, M}, input.options());
    int block_size = 256;
    fused_matmul_dropout_softmax_kernel<<<B, block_size>>>(
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        B, N, M, dropout_p
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_matmul_dropout_softmax_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int B,
    int N,
    int M,
    float dropout_p
);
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
            x,
            self.matmul.weight,
            self.matmul.bias,
            x.size(0),
            x.size(1),
            self.matmul.out_features,
            self.dropout.p
        )