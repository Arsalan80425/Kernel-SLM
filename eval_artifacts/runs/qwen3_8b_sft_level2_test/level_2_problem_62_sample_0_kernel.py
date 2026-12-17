import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear + group_norm + leaky_relu + sum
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
    val = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void linear_gn_leaky_relu_sum_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    const float* gamma,
    const float* beta,
    int M,
    int K,
    int C,
    float eps,
    float negative_slope
) {
    int group_idx = blockIdx.x;
    int num_channels_per_group = C;
    
    // Linear layer computation
    int tid = threadIdx.x;
    int stride = blockDim.x;
    for (int i = tid; i < K; i += stride) {
        float sum = 0.0f;
        for (int m = 0; m < M; ++m) {
            int input_idx = m * K + i;
            sum += input[input_idx];
        }
        output[i] = sum * weight[i] + bias[i];
    }

    // Group normalization
    float sum = block_reduce_sum(output[0]);
    float mean = sum / K;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        float x = output[i] - mean;
        output[i] = x * gamma[i] + beta[i];
    }
    float sum_sq = block_reduce_sum(output[0] * output[0]);
    float var = sum_sq / K - mean * mean;
    float inv_std = rsqrtf(var + eps);

    // Leaky ReLU and sum
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        output[i] = fmaxf(output[i] * inv_std, negative_slope * output[i]);
        output[i] = output[i] + output[i];
    }
}

torch::Tensor linear_gn_leaky_relu_sum_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor gamma,
    torch::Tensor beta,
    int num_groups,
    float eps,
    float negative_slope
) {
    int M = input.size(0);
    int K = input.size(1);
    int C = weight.size(0);
    auto output = torch::empty_like(input);

    int num_blocks = num_groups;
    int threads_per_block = 256;
    linear_gn_leaky_relu_sum_kernel<<<num_blocks, threads_per_block>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        gamma.const_data_ptr<float>(),
        beta.const_data_ptr<float>(),
        M,
        K,
        C,
        eps,
        negative_slope
    );

    return output;
}
"""

cpp_src = """
torch::Tensor linear_gn_leaky_relu_sum_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor gamma,
    torch::Tensor beta,
    int num_groups,
    float eps,
    float negative_slope
);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['linear_gn_leaky_relu_sum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_groups, eps=1e-5, negative_slope=0.01):
        super().__init__()
        self.fc = nn.Linear(input_size, hidden_size)
        self.gn = nn.GroupNorm(num_groups=num_groups, num_channels=hidden_size, eps=eps)
        self.leaky_relu = nn.LeakyReLU(negative_slope=negative_slope)

    def forward(self, x):
        return custom_ops.linear_gn_leaky_relu_sum_cuda(
            x,
            self.fc.weight,
            self.fc.bias,
            self.gn.weight,
            self.gn.bias,
            self.gn.num_groups,
            self.gn.eps,
            self.leaky_relu.negative_slope
        )