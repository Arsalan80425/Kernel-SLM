import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
source = """
#include <torch/extension.h>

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

    val = (threadIdx.x < (blockDim.x + WARP_SIZE - 1) / WARP_SIZE) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void fused_ops_kernel(
    const float* input,
    float* output,
    const float* gamma,
    const float* beta,
    float eps,
    int N,
    int G,
    int C_prime,
    int H,
    int W,
    int S
) {
    int group_idx = blockIdx.x;
    int n = group_idx / G;
    int g = group_idx % G;

    int c_start = g * C_prime;
    int c_end = (g + 1) * C_prime;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int c = c_start; c < c_end; ++c) {
        for (int h = 0; h < H; ++h) {
            for (int w = 0; w < W; ++w) {
                int idx = ((n * G + g) * C_prime + c) * H * W + h * W + w;
                sum += input[idx];
                sum_sq += input[idx] * input[idx];
            }
        }
    }

    float mean = block_reduce_sum(sum) / (C_prime * H * W);
    float variance = (block_reduce_sum(sum_sq) / (C_prime * H * W)) - (mean * mean);
    variance = fmaxf(variance, eps);

    for (int c = c_start; c < c_end; ++c) {
        for (int h = 0; h < H; ++h) {
            for (int w = 0; w < W; ++w) {
                int idx = ((n * G + g) * C_prime + c) * H * W + h * W + w;
                float normalized = (input[idx] - mean) / sqrtf(variance);
                output[idx] = normalized * gamma[c] + beta[c];
            }
        }
    }
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    float eps,
    int N,
    int G,
    int C_prime,
    int H,
    int W
) {
    int total_groups = N * G;
    int output_size = input.numel();
    torch::Tensor output = torch::empty_like(input);

    fused_ops_kernel<<<total_groups, 256>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        gamma.const_data_ptr<float>(),
        beta.const_data_ptr<float>(),
        eps,
        N,
        G,
        C_prime,
        H,
        W,
        1
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, float eps, int N, int G, int C_prime, int H, int W);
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, groups, num_groups):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.batch_norm = nn.BatchNorm2d(out_channels)
        self.tanh = nn.Tanh()
        self.max_pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.group_norm = nn.GroupNorm(num_groups=num_groups, num_channels=out_channels)

    def forward(self, x):
        x = self.conv_transpose(x)
        x = self.batch_norm(x)
        x = self.tanh(x)
        x = self.max_pool(x)
        return fused_ops.fused_ops_cuda(
            x,
            self.group_norm.weight,
            self.group_norm.bias,
            self.group_norm.eps,
            x.size(0),
            self.group_norm.num_groups,
            self.group_norm.num_channels,
            x.size(2),
            x.size(3)
        )