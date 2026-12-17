import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused matmul, dropout, and softmax
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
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

    if (wid == 0) {
        val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0.0f;
        val = warp_reduce_sum(val);
    }

    return val;
}

__global__ void matmul_dropout_softmax_kernel(
    const float* weight, const float* bias,
    float* output, const float* input, int batch_size,
    int in_features, int out_features, float dropout_p
) {
    int batch_idx = blockIdx.x;
    int tid = threadIdx.x;

    // Load input and apply dropout
    float val = input[batch_idx * in_features + tid];
    if (tid < in_features) {
        float keep_prob = 1.0f - dropout_p;
        val = (rand() / (float)RAND_MAX) < keep_prob ? val / keep_prob : 0.0f;
    }

    // Load weight and bias
    float w = tid < out_features ? weight[tid * out_features] : 0.0f;
    float b = tid < out_features ? bias[tid] : 0.0f;

    // Compute matmul result
    float matmul_val = val * w + b;

    // Apply softmax
    __shared__ float max_val, sum;

    if (tid == 0) {
        max_val = -INFINITY;
        sum = 0.0f;
    }

    // Compute max
    max_val = block_reduce_sum(max(matmul_val, max_val));
    if (tid == 0) {
        sum = block_reduce_sum(exp(matmul_val - max_val));
    }

    // Compute softmax
    if (tid < out_features) {
        output[batch_idx * out_features + tid] = exp(matmul_val - max_val) / sum;
    }
}

torch::Tensor fused_matmul_dropout_softmax_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int in_features, int out_features, float dropout_p
) {
    auto output = torch::empty({input.size(0), out_features}, input.options());
    int batch_size = input.size(0);

    dim3 grid(batch_size);
    dim3 block(out_features);

    matmul_dropout_softmax_kernel<<<grid, block>>>(
        weight.data_ptr<float>(), bias.data_ptr<float>(),
        output.data_ptr<float>(), input.data_ptr<float>(),
        batch_size, in_features, out_features, dropout_p
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_matmul_dropout_softmax_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int in_features, int out_features, float dropout_p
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
            x, self.matmul.weight, self.matmul.bias,
            self.matmul.in_features, self.matmul.out_features,
            self.dropout.p
        )