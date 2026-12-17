import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernels for fused operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cublasLt.h>

__global__ void fused_group_norm_tanh_hardswish_kernel(
    const float *input, float *output, int N, int C, int H, int W,
    int groups, int C_per_group, float eps) {
    int n = blockIdx.x;
    int c = blockIdx.y;
    int h = blockIdx.z;
    int w = threadIdx.x;
    int group = c / C_per_group;
    int c_in_group = c % C_per_group;

    int idx = ((n * C + c) * H + h) * W + w;
    float x = input[idx];

    float mean, inv_std;

    // Compute mean and variance for group
    float sum = 0.0f;
    for (int i = threadIdx.x; i < C_per_group; i += blockDim.x) {
        sum += input[((n * C + c + i * H + h) * W + w)];
    }
    float mean = sum / C_per_group;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < C_per_group; i += blockDim.x) {
        float val = input[((n * C + c + i * H + h) * W + w)] - mean;
        sum_sq += val * val;
    }
    float variance = sum_sq / C_per_group + eps;
    inv_std = rsqrtf(variance);

    // Normalize and apply activation
    float normalized = (x - mean) * inv_std;
    float tanh_val = tanhf(normalized);
    float hardswish_val = tanhf(tanh_val) * (tanh_val + 3.0f) / 6.0f;

    // Write to output
    output[idx] = hardswish_val;
}

__global__ void logsumexp_kernel(
    const float *input, float *output, int N, int C, int H, int W,
    int groups, int C_per_group) {
    int n = blockIdx.x;
    int c = blockIdx.y;
    int h = blockIdx.z;
    int w = threadIdx.x;

    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < C_per_group; i += blockDim.x) {
        int idx = ((n * C + c + i * H + h) * W + w);
        max_val = fmaxf(max_val, input[idx]);
    }
    __shared__ float max_shared[1024];
    max_shared[threadIdx.x] = max_val;
    __syncthreads();

    max_val = fmaxf(max_shared[0], max_shared[1], max_shared[2], max_shared[3], max_shared[4],
                    max_shared[5], max_shared[6], max_shared[7], max_shared[8], max_shared[9],
                    max_shared[10], max_shared[11], max_shared[12], max_shared[13],
                    max_shared[14], max_shared[15], max_shared[16], max_shared[17],
                    max_shared[18], max_shared[19], max_shared[20], max_shared[21],
                    max_shared[22], max_shared[23], max_shared[24], max_shared[25],
                    max_shared[26], max_shared[27], max_shared[28], max_shared[29],
                    max_shared[30], max_shared[31]);

    float sum = 0.0f;
    for (int i = threadIdx.x; i < C_per_group; i += blockDim.x) {
        int idx = ((n * C + c + i * H + h) * W + w);
        sum += expf(input[idx] - max_val);
    }
    sum = fsum_reduce(sum);
    output[((n * C + c) * H + h) * W + w] = logf(sum) + max_val;
}

torch::Tensor fused_group_norm_tanh_hardswish_cuda(torch::Tensor input, int groups, float eps) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int C_per_group = C / groups;

    auto output = torch::empty_like(input);
    dim3 block(256);
    dim3 grid(N, C, H, W);

    fused_group_norm_tanh_hardswish_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, H, W,
        groups, C_per_group, eps
    );

    return output;
}

torch::Tensor logsumexp_cuda(torch::Tensor input, int groups, int C_per_group) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    auto output = torch::empty({N, 1, H, W}, input.options());
    dim3 block(256);
    dim3 grid(N, C, H, W);

    logsumexp_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, H, W,
        groups, C_per_group
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_group_norm_tanh_hardswish_cuda(torch::Tensor input, int groups, float eps);
torch::Tensor logsumexp_cuda(torch::Tensor input, int groups, int C_per_group);
"""

# Load CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_group_norm_tanh_hardswish_cuda', 'logsumexp_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, groups, eps=1e-5):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.group_norm = nn.GroupNorm(groups, out_channels, eps=eps)
        self.tanh = nn.Tanh()
        self.hard_swish = nn.Hardswish()

    def forward(self, x):
        x_conv = fused_ops.fused_group_norm_tanh_hardswish_cuda(x, self.group_norm.num_groups, self.group_norm.eps)
        x_logsumexp = fused_ops.logsumexp_cuda(x_conv, self.group_norm.num_groups, self.group_norm.num_channels // self.group_norm.num_groups)
        return x_logsumexp