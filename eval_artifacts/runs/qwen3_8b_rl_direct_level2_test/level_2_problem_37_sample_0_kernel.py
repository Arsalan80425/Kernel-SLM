import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused kernel for matmul, Swish, bias add, and GroupNorm
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void fused_kernel(
    const float* matmul_weights, const float* matmul_bias,
    const float* input, float* output,
    const float* bias,
    int M, int K, int N,
    int num_groups, int group_size
) {
    extern __shared__ float sdata[];

    int batch_idx = blockIdx.x;
    int group_idx = threadIdx.x / WARP_SIZE;
    int warp_idx = threadIdx.x % WARP_SIZE;
    int lane_idx = threadIdx.x % WARP_SIZE;

    if (batch_idx >= M) return;

    // Load input and compute matmul
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        int input_idx = batch_idx * K + k;
        float val = input[input_idx];
        sum += val * matmul_weights[k * N + group_idx * group_size + lane_idx];
    }

    // Apply Swish and add bias
    sum += matmul_bias[group_idx * group_size + lane_idx];
    float swish = sum * (1.0f / (1.0f + expf(-sum)));

    // Store to shared memory
    sdata[group_idx * WARP_SIZE + warp_idx] = swish;
    __syncthreads();

    // Warp reduction
    for (int mask = 16; mask > 0; mask >>= 1) {
        swish += __shfl_xor_sync(0xffffffff, swish, mask);
    }

    // Group reduction
    if (lane_idx == 0) {
        float group_sum = warp_reduce_sum(swish);
        float group_mean = group_sum / group_size;
        float group_var = 0.0f;
        for (int k = 0; k < group_size; ++k) {
            int input_idx = batch_idx * K + k;
            float val = input[input_idx];
            val = (val * matmul_weights[k * N + group_idx * group_size + warp_idx]) * (1.0f / (1.0f + expf(-val * matmul_weights[k * N + group_idx * group_size + warp_idx])));
            val -= group_mean;
            group_var += val * val;
        }
        group_var /= group_size;
        group_var = sqrtf(group_var + 1e-5f);
        sdata[group_idx * N + batch_idx] = group_var;
    }

    __syncthreads();

    if (lane_idx == 0) {
        float group_var = sdata[group_idx * N + batch_idx];
        for (int k = 0; k < group_size; ++k) {
            int input_idx = batch_idx * K + k;
            float val = input[input_idx];
            val = (val * matmul_weights[k * N + group_idx * group_size + warp_idx]) * (1.0f / (1.0f + expf(-val * matmul_weights[k * N + group_idx * group_size + warp_idx])));
            val -= sdata[group_idx * N + batch_idx * N + group_idx * group_size + warp_idx];
            val /= sdata[group_idx * N + batch_idx * N + group_idx * group_size + warp_idx];
            val += bias[k];
            output[batch_idx * N + k] = val;
        }
    }
}

torch::Tensor fused_op(
    torch::Tensor input,
    torch::Tensor matmul_weights,
    torch::Tensor matmul_bias,
    torch::Tensor bias,
    int num_groups,
    int group_size
) {
    int M = input.size(0);
    int K = input.size(1);
    int N = matmul_weights.size(0);
    int group_size = N / num_groups;

    auto output = torch::empty({M, N}, input.options());

    dim3 grid(M);
    dim3 block(num_groups * WARP_SIZE);
    size_t shared_mem_size = num_groups * WARP_SIZE * sizeof(float) + N * sizeof(float);

    fused_kernel<<<grid, block, shared_mem_size>>>(
        matmul_weights.data_ptr<float>(),
        matmul_bias.data_ptr<float>(),
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        bias.data_ptr<float>(),
        M, K, N,
        num_groups, group_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_op(torch::Tensor input, torch::Tensor matmul_weights, torch::Tensor matmul_bias, torch::Tensor bias, int num_groups, int group_size);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_op'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, bias_shape):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.group_norm = nn.GroupNorm(num_groups, out_features)

    def forward(self, x):
        return fused_ops.fused_op(
            x,
            self.matmul.weight,
            self.matmul.bias,
            self.bias,
            self.group_norm.num_groups,
            self.group_norm.num_channels // self.group_norm.num_groups
        )