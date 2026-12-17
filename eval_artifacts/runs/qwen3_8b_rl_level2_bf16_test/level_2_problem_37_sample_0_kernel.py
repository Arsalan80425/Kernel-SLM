```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused matmul + bias + Swish + bias add and GroupNorm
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

__global__ void fused_matmul_bias_swish_add_bias_kernel(
    const float* A, const float* B, float* C, const float* bias, 
    int M, int K, int N, 
    int S_A, int S_B, int S_C
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;

    const int row = idx / N;
    const int col = idx % N;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        const float a = A[row * S_A + k];
        const float b = B[k * S_B + col];
        sum += a * b;
    }

    const float x = sum + bias[col];
    const float swish = x * (1.0f / (1.0f + expf(-x)));
    C[idx * S_C] = swish;
}

__global__ void group_norm_kernel(
    const float* input, float* output,
    const float* gamma, const float* beta,
    int N, int C, int H, int W,
    int groups, float eps
) {
    const int group_idx = blockIdx.x;
    const int num_channels_per_group = C / groups;

    const int c_start = group_idx * num_channels_per_group;
    const int c_end = c_start + num_channels_per_group;

    const int h = blockIdx.y;
    const int w = blockIdx.z;

    const int tid = threadIdx.x;

    const int input_offset = (h * W + w) * N * C + c_start;
    const int output_offset = input_offset;

    float sum = 0.0f;
    for (int c = c_start; c < c_end; ++c) {
        sum += input[input_offset + c * N * H * W];
    }
    const float mean = sum / num_channels_per_group;

    sum = 0.0f;
    for (int c = c_start; c < c_end; ++c) {
        const float val = input[input_offset + c * N * H * W] - mean;
        sum += val * val;
    }
    const float inv_std = rsqrtf(sum / num_channels_per_group + eps);

    for (int c = c_start; c < c_end; ++c) {
        const int i = input_offset + c * N * H * W;
        const int o = output_offset + c * N * H * W;
        const float x = (input[i] - mean) * inv_std;
        output[o] = x * gamma[c] + beta[c];
    }
}

torch::Tensor fused_matmul_bias_swish_add_bias_cuda(
    torch::Tensor A, torch::Tensor B, torch::Tensor bias
) {
    const int M = A.size(0);
    const int K = A.size(1);
    const int N = B.size(0);
    const int S_A = A.stride(0);
    const int S_B = B.stride(1);
    const int S_C = N;

    const int num_elements = M * N;
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;

    auto output = torch::empty({M, N}, A.options());
    fused_matmul_bias_swish_add_bias_kernel<<<grid_size, block_size>>>(
        A.const_data_ptr<float>(),
        B.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        M, K, N, S_A, S_B, S_C
    );

    return output;
}

torch::Tensor group_norm_cuda(
    torch::Tensor input, torch::Tensor gamma, torch::Tensor beta,
    int groups, float eps
) {
    const int N = input.size(0);
    const int C = input.size(1);
    const int H = input.size(2);
    const int W = input.size(3);
    const int num_channels_per_group = C / groups;

    const dim3 grid(groups, H, W);
    const dim3 block(32);

    auto output = torch::empty_like(input);
    group_norm_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        gamma.const_data_ptr<float>(),
        beta.const_data_ptr<float>(),
        N, C, H, W,
        groups, eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_matmul_bias_swish_add_bias_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias);
torch::Tensor group_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, int groups, float eps);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_matmul_bias_swish_add_bias_cuda', 'group_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, bias_shape):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.group_norm = nn.GroupNorm(num_groups, out_features)

    def forward(self, x):
        x = fused_ops.fused_matmul_bias_swish_add_bias_cuda(
            self.matmul