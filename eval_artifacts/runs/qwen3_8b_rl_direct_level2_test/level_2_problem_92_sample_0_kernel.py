import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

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

__global__ void group_norm_kernel(const float* input, float* output, int N, int C, int H, int W, int G, float eps) {
    int n = blockIdx.x;
    int g = blockIdx.y;
    int c = blockIdx.z;

    int num_channels_per_group = C / G;
    int channels_in_group = num_channels_per_group;

    int tid = threadIdx.x;
    int stride = blockDim.x;

    for (int i = tid; i < channels_in_group; i += stride) {
        int input_offset = n * C * H * W + g * num_channels_per_group * H * W + i * H * W;
        float sum = 0.0f;
        float max_val = -INFINITY;

        for (int h = 0; h < H; ++h) {
            for (int w = 0; w < W; ++w) {
                int idx = input_offset + h * W + w;
                float val = input[idx];
                sum += val;
                max_val = fmaxf(max_val, val);
            }
        }

        float mean = sum / (H * W);
        float var = (block_reduce_sum((val - mean) * (val - mean)) / (H * W)) + eps;
        float inv_std = rsqrtf(var);

        for (int h = 0; h < H; ++h) {
            for (int w = 0; w < W; ++w) {
                int idx = input_offset + h * W + w;
                output[idx] = (input[idx] - mean) * inv_std;
            }
        }
    }
}

__global__ void tanh_hardswish_kernel(const float* input, float* output, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H * W) return;

    float x = input[idx];
    float x_clamped = fminf(fmaxf(x + 3.0f, 0.0f), 6.0f);
    output[idx] = x * x_clamped / 6.0f;
}

__global__ void residual_logsumexp_kernel(const float* input, float* output, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H * W) return;

    float max_val = -INFINITY;
    for (int i = 0; i < C; ++i) {
        int input_idx = idx + i * N * H * W;
        max_val = fmaxf(max_val, input[input_idx]);
    }

    float sum = 0.0f;
    for (int i = 0; i < C; ++i) {
        int input_idx = idx + i * N * H * W;
        sum += expf(input[input_idx] - max_val);
    }

    output[idx] = logf(sum) + max_val;
}

torch::Tensor group_norm_cuda(torch::Tensor input, int G, float eps) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    torch::Tensor output = torch::empty_like(input);
    int block_size = 256;
    int grid_size = N * G * C;

    group_norm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W, G, eps
    );

    return output;
}

torch::Tensor tanh_hardswish_cuda(torch::Tensor input) {
    int num_elements = input.numel();
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    torch::Tensor output = torch::empty_like(input);
    tanh_hardswish_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input.size(0), input.size(1), input.size(2), input.size(3)
    );

    return output;
}

torch::Tensor residual_logsumexp_cuda(torch::Tensor input) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    torch::Tensor output = torch::empty({N, 1, H, W}, input.options());
    int block_size = 256;
    int grid_size = N * H * W;

    residual_logsumexp_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor group_norm_cuda(torch::Tensor input, int G, float eps);
torch::Tensor tanh_hardswish_cuda(torch::Tensor input);
torch::Tensor residual_logsumexp_cuda(torch::Tensor input);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['group_norm_cuda', 'tanh_hardswish_cuda', 'residual_logsumexp_cuda'],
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
        x_conv = self.conv(x)
        x_norm = custom_ops.group_norm_cuda(x_conv, self.group_norm.num_groups, self.group_norm.eps)
        x_tanh = custom_ops.tanh_hardswish_cuda(x_norm)
        x_hard_swish = custom_ops.tanh_hardswish_cuda(x_tanh)
        x_res = x_conv + x_hard_swish
        x_logsumexp = custom_ops.residual_logsumexp_cuda(x_res)
        return x_logsumexp