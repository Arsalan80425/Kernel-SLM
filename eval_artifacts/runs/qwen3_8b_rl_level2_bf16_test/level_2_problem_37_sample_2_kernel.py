import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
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

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0.0f;
    if (wid == 0) {
        val = warp_reduce_sum(val);
    }
    return val;
}

__global__ void swish_add_kernel(const float* input, const float* bias, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float x = input[idx];
        float sigmoid_x = 1.0f / (1.0f + expf(-x));
        output[idx] = x * sigmoid_x + bias[idx];
    }
}

torch::Tensor swish_add_cuda(torch::Tensor input, torch::Tensor bias) {
    auto output = torch::empty_like(input);
    int64_t size = input.numel();
    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    swish_add_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), bias.data_ptr<float>(), output.data_ptr<float>(), size);
    return output;
}

__global__ void group_norm_kernel(const float* input, float* output, const float* gamma, const float* beta, 
                                  float* running_mean, float* running_var, bool training, 
                                  int N, int C, int H, int W, int G, float eps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H * W) return;

    int n = idx / (C * H * W);
    int remainder = idx % (C * H * W);
    int c = remainder / (H * W);
    int hw = remainder % (H * W);
    int h = hw / W;
    int w = hw % W;

    int group_channels = C / G;
    int group_idx = c / group_channels;
    int group_c_start = group_idx * group_channels;
    int group_c_end = group_idx * group_channels + group_channels;

    float sum = 0.0f;
    for (int i = w; i < group_c_end; i += blockDim.x) {
        sum += input[((n * C + i) * H + h) * W + w];
    }
    sum = block_reduce_sum(sum);

    float sum_sq = 0.0f;
    for (int i = w; i < group_c_end; i += blockDim.x) {
        float val = input[((n * C + i) * H + h) * W + w];
        sum_sq += val * val;
    }
    sum_sq = block_reduce_sum(sum_sq);

    float mean = sum / group_channels;
    float var = (sum_sq - sum * mean) / group_channels;

    if (training) {
        atomicAdd(running_mean + group_idx, (mean - running_mean[group_idx]) * 0.1f);
        atomicAdd(running_var + group_idx, (var - running_var[group_idx]) * 0.1f);
    }

    float inv_std = rsqrtf(var + eps);
    for (int i = w; i < group_c_end; i += blockDim.x) {
        int input_idx = ((n * C + i) * H + h) * W + w;
        float normalized = (input[input_idx] - mean) * inv_std;
        output[input_idx] = normalized * gamma[i] + beta[i];
    }
}

torch::Tensor group_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, 
                              torch::Tensor running_mean, torch::Tensor running_var, 
                              bool training, int num_groups, float eps) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int total_elements = N * C * H * W;

    auto output = torch::empty_like(input);

    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    group_norm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        training,
        N, C, H, W,
        num_groups,
        eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor swish_add_cuda(torch::Tensor input, torch::Tensor bias);
torch::Tensor group_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, 
                              torch::Tensor running_mean, torch::Tensor running_var, 
                              bool training, int num_groups, float eps);
"""

# Load CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['swish_add_cuda', 'group_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, bias_shape):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.group_norm = nn.GroupNorm(num_groups, out_features)

    def forward(self, x):
        x = self.matmul(x)
        x = fused_ops.swish_add_cuda(x, self.bias)
        return fused_ops.group_norm_cuda(
            x,
            self.group_norm.weight,
            self.group_norm.bias,
            self.group_norm.running_mean,
            self.group_norm.running_var,
            self.training,
            self.group_norm.num_groups,
            self.group_norm.eps
        )