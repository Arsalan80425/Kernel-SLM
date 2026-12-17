import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused linear, dropout, and softmax
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, mask));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_max(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_max(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : -INFINITY;
    val = warp_reduce_max(val);
    return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_sum(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void fused_matmul_dropout_softmax_kernel(const float* input, const float* weight, const float* bias, const float* dropout_mask, float dropout_p, float* output, int batch_size, int in_features, int out_features) {
    int row = blockIdx.x;
    if (row >= batch_size) return;

    const float* row_input = input + row * in_features;
    const float* row_weight = weight + row * out_features * in_features;
    const float* row_bias = bias + row * out_features;

    float* output_row = output + row * out_features;

    // Matmul
    float* shared = sharedMem;
    int tid = threadIdx.x;
    int cols_per_thread = (out_features + blockDim.x - 1) / blockDim.x;

    for (int i = tid; i < out_features; i += blockDim.x) {
        float sum = 0.0f;
        for (int j = 0; j < in_features; ++j) {
            int idx = i * in_features + j;
            sum += row_input[j] * row_weight[idx];
        }
        shared[i] = sum + row_bias[i];
    }
    __syncthreads();

    // Apply dropout
    for (int i = tid; i < out_features; i += blockDim.x) {
        if (i < cols_per_thread) {
            shared[i] = (dropout_mask[i] > dropout_p) ? shared[i] : 0.0f;
        }
    }
    __syncthreads();

    // Find max
    float max_val = -INFINITY;
    for (int i = tid; i < out_features; i += blockDim.x) {
        max_val = fmaxf(max_val, shared[i]);
    }
    max_val = block_reduce_max(max_val);
    __shared__ float s_max;
    if (threadIdx.x == 0) s_max = max_val;
    __syncthreads();

    // Compute sum of exp(shared[i] - max_val)
    float sum_exp = 0.0f;
    for (int i = tid; i < out_features; i += blockDim.x) {
        sum_exp += expf(shared[i] - s_max);
    }
    sum_exp = block_reduce_sum(sum_exp);
    __syncthreads();

    // Compute softmax
    for (int i = tid; i < out_features; i += blockDim.x) {
        if (i < cols_per_thread) {
            output_row[i] = expf(shared[i] - s_max) / sum_exp;
        }
    }
}

torch::Tensor fused_matmul_dropout_softmax_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor dropout_mask, float dropout_p) {
    int batch_size = input.size(0);
    int in_features = input.size(1);
    int out_features = weight.size(0);

    auto output = torch::empty({batch_size, out_features}, input.options());

    const int block_size = 256;
    dim3 grid(batch_size);
    dim3 block(block_size);
    size_t shared_mem = (out_features + block_size - 1) / block_size * sizeof(float);

    fused_matmul_dropout_softmax_kernel<<<grid, block, shared_mem>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        dropout_mask.data_ptr<float>(),
        dropout_p,
        output.data_ptr<float>(),
        batch_size,
        in_features,
        out_features
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_matmul_dropout_softmax_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor dropout_mask, float dropout_p);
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
        in_features = x.size(1)
        out_features = self.matmul.weight.size(0)
        dropout_mask = torch.bernoulli(torch.full((out_features,), 1 - self.dropout.p, device=x.device))
        
        return fused_ops.fused_matmul_dropout_softmax_cuda(
            x, 
            self.matmul.weight, 
            self.matmul.bias, 
            dropout_mask, 
            self.dropout.p
        )