import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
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

__global__ void sigmoid_kernel(const float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = 1.0f / (1.0f + expf(-input[idx]));
    }
}

__global__ void add_scale_kernel(const float* input, const float* bias, const float* scale, float* output,
                                 int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H * W) return;

    int n = idx / (C * H * W);
    int c = (idx / (H * W)) % C;
    int h = (idx / W) % H;
    int w = idx % W;

    int group_idx = c / num_groups;
    int group_channels = C / num_groups;
    int group_size = H * W;

    float sum = 0.0f;
    for (int i = 0; i < group_size; ++i) {
        int idx_in_group = group_idx * group_channels * H * W + c % group_channels * H * W + h * W + w;
        sum += input[idx_in_group];
    }

    float mean = sum / group_size;
    float var = 0.0f;
    for (int i = 0; i < group_size; ++i) {
        int idx_in_group = group_idx * group_channels * H * W + c % group_channels * H * W + h * W + w;
        float diff = input[idx_in_group] - mean;
        var += diff * diff;
    }
    var = block_reduce_sum(var) / group_size;

    float inv_std = rsqrtf(var + eps);
    float normalized = (input[idx] - mean) * inv_std;
    output[idx] = normalized * scale[c] + bias[c];
}

torch::Tensor sigmoid_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int size = input.numel();
    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    sigmoid_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), size);
    return output;
}

torch::Tensor add_scale_cuda(torch::Tensor input, torch::Tensor bias, torch::Tensor scale, int num_groups, float eps) {
    auto output = torch::empty_like(input);
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int group_size = H * W;

    const int block_size = 256;
    int num_blocks = (N * C * H * W + block_size - 1) / block_size;

    add_scale_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), bias.data_ptr<float>(),
                                                scale.data_ptr<float>(), output.data_ptr<float>(),
                                                N, C, H, W, num_groups, eps);

    return output;
}
"""

cpp_src = """
torch::Tensor sigmoid_cuda(torch::Tensor input);
torch::Tensor add_scale_cuda(torch::Tensor input, torch::Tensor bias, torch::Tensor scale, int num_groups, float eps);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['sigmoid_cuda', 'add_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups, bias_shape, scale_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scale = nn.Parameter(torch.randn(scale_shape))
        self.group_norm = nn.GroupNorm(num_groups, out_channels)

    def forward(self, x):
        x = self.conv(x)
        x = fused_ops.add_scale_cuda(x, self.bias, self.scale, self.group_norm.num_groups, self.group_norm.eps)
        x = fused_ops.sigmoid_cuda(x)
        return x