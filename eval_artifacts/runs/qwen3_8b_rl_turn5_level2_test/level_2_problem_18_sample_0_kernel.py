import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code with corrected output shape
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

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

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void fused_ops_kernel(const float* input, float* output, const float* weight, const float* bias, int M, int K) {
    int batch_idx = blockIdx.x;
    int tid = threadIdx.x;

    float sum_val = 0.0f;

    // Linear layer computation
    for (int i = tid; i < K; i += blockDim.x) {
        float val = input[batch_idx * K + i] * weight[i * M + batch_idx] + bias[batch_idx];
        sum_val += val;
    }
    sum_val = block_reduce_sum(sum_val);

    if (tid == 0) {
        float max_val = -INFINITY;
        float sum_exp = 0.0f;

        // Max operation
        for (int i = 0; i < K; i++) {
            float val = input[batch_idx * K + i] * weight[i * M + batch_idx] + bias[batch_idx];
            max_val = fmaxf(max_val, val);
        }

        // LogSumExp computation
        for (int i = 0; i < K; i++) {
            float val = input[batch_idx * K + i] * weight[i * M + batch_idx] + bias[batch_idx];
            sum_exp += expf(val - max_val);
        }
        float log_sum = logf(sum_exp) + max_val;

        // Second LogSumExp
        float max2 = -INFINITY;
        sum_exp = 0.0f;
        for (int i = 0; i < K; i++) {
            float val = input[batch_idx * K + i] * weight[i * M + batch_idx] + bias[batch_idx];
            max2 = fmaxf(max2, val);
        }
        for (int i = 0; i < K; i++) {
            float val = input[batch_idx * K + i] * weight[i * M + batch_idx] + bias[batch_idx];
            sum_exp += expf(val - max2);
        }
        log_sum = logf(sum_exp) + max2;

        output[batch_idx * 1] = log_sum;
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    int M = input.size(0);
    int K = input.size(1);
    auto output = torch::empty({M, 1}, input.options());

    dim3 grid(M);
    dim3 block(256);

    fused_ops_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        M,
        K
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        return fused_ops.fused_ops_cuda(x, self.linear.weight, self.linear.bias)