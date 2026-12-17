import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear + dropout + softmax
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, mask));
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
    val = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__device__ __forceinline__ float block_reduce_max(float val) {
    const int num_warps = blockDim.x / WARP_SIZE;
    val = warp_reduce_max(val);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = val;
    }
    __syncthreads();
    val = (lane_id < num_warps) ? shm[lane_id] : -INFINITY;
    val = warp_reduce_max(val);
    return val;
}

__global__ void fused_linear_dropout_softmax_kernel(
    const float* weight, const float* bias,
    float* output, const float* input,
    float dropout_p, int M, int K
) {
    extern __shared__ float sdata[];

    int row = blockIdx.x;
    if (row >= M) return;

    float* sdata_row = sdata;
    int tid = threadIdx.x;

    // Load input and compute sum
    float sum = 0.0f;
    for (int i = tid; i < K; i += blockDim.x) {
        float val = input[row * K + i];
        val *= (rand() / (float)RAND_MAX > dropout_p) ? 1.0f : 0.0f;
        sum += val;
    }
    sum = block_reduce_sum(sum);

    // Compute max and softmax
    float max_val = block_reduce_max(sum);
    float sum_exp = 0.0f;
    for (int i = tid; i < K; i += blockDim.x) {
        float val = input[row * K + i];
        val *= (rand() / (float)RAND_MAX > dropout_p) ? 1.0f : 0.0f;
        sum_exp += expf(val - max_val);
    }
    sum_exp = block_reduce_sum(sum_exp);

    // Write output
    for (int i = tid; i < K; i += blockDim.x) {
        output[row * K + i] = (sum_exp > 0) ? (expf(input[row * K + i] - max_val) / sum_exp) : 0.0f;
    }
}

torch::Tensor fused_op_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float dropout_p
) {
    int M = input.size(0);
    int K = input.size(1);
    auto output = torch::empty_like(input);
    
    dim3 grid(M);
    dim3 block(256);
    size_t shared_mem = (256 + 256) * sizeof(float);
    
    fused_linear_dropout_softmax_kernel<<<grid, block, shared_mem>>>(
        weight.data_ptr<float>(), bias.data_ptr<float>(),
        output.data_ptr<float>(), input.data_ptr<float>(),
        dropout_p, M, K
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_op_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float dropout_p);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_op_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, dropout_p):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, x):
        return fused_ops.fused_op_cuda(x, self.matmul.weight, self.matmul.bias, self.dropout.p)