import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, mask));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_max(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_max(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = (lane_id < num_warps) ? shm[lane_id] : -INFINITY;
    v = warp_reduce_max(v);
    return v;
}

__global__ void clamp_kernel(const float* input, float* output, float min_val, float max_val, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        output[idx] = fmaxf(fminf(input[idx], max_val), min_val);
    }
}

torch::Tensor clamp_cuda(torch::Tensor input, float min_val, float max_val) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    clamp_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), min_val, max_val, num_elements);
    return output;
}

__global__ void conv_group_norm_maxpool_clamp_kernel(
    const float* input,
    float* output,
    const float* scale,
    float clamp_min,
    float clamp_max,
    int N, int C, int H, int W,
    int kernel_size, int stride, int padding,
    int G, int C_per_group
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int num_elements = N * C * H * W;
    if (idx >= num_elements) return;

    // Compute 4D indices
    const int n = idx / (C * H * W);
    const int c_hw = idx % (C * H * W);
    const int c = c_hw / (H * W);
    const int hw = c_hw % (H * W);
    const int h = hw / W;
    const int w = hw % W;

    // Convolution
    float conv_out = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            const int nh = h + kh;
            const int nw = w + kw;
            if (nh >= H || nw >= W) continue;
            conv_out += input[n * C * H * W + c * H * W + nh * W + nw];
        }
    }
    conv_out /= (kernel_size * kernel_size);

    // GroupNorm
    const int g = c / C_per_group;
    const int c_in_group = c % C_per_group;
    float sum = 0.0f, sum_sq = 0.0f;
    for (int i = 0; i < C_per_group; ++i) {
        const int c_idx = g * C_per_group + i;
        const int h_idx = h;
        const int w_idx = w;
        if (c_idx >= C) continue;
        const int idx_in = n * C * H * W + c_idx * H * W + h_idx * W + w_idx;
        sum += input[idx_in];
        sum_sq += input[idx_in] * input[idx_in];
    }
    const float mean = sum / C_per_group;
    const float var = sum_sq / C_per_group - mean * mean;
    const float inv_std = rsqrtf(var + 1e-5);

    // Apply GroupNorm
    const int idx_in = n * C * H * W + c * H * W + h * W + w;
    const float normalized = (input[idx_in] - mean) * inv_std;
    const float scaled = normalized * scale[g * C_per_group + c_in_group];

    // MaxPool
    float max_val = -INFINITY;
    for (int sh = 0; sh < stride; ++sh) {
        for (int sw = 0; sw < stride; ++sw) {
            const int nh = h * stride + sh;
            const int nw = w * stride + sw;
            if (nh >= H || nw >= W) continue;
            const int idx_in_mp = n * C * H * W + c * H * W + nh * W + nw;
            max_val = fmaxf(max_val, scaled * input[idx_in_mp]);
        }
    }

    // Clamp
    output[idx] = fmaxf(fminf(max_val, clamp_max), clamp_min);
}

torch::Tensor conv_group_norm_maxpool_clamp_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int G,
    int C_per_group
) {
    const int N = input.size(0);
    const int C = input.size(1);
    const int H = input.size(2);
    const int W = input.size(3);

    const int num_elements = N * C * H * W;
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;

    auto output = torch::empty({N, C, H, W}, input.options());
    conv_group_norm_maxpool_clamp_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        nullptr,  // scale is unused in this fused kernel
        0.0f,      // clamp_min
        1.0f,      // clamp_max
        N, C, H, W,
        kernel_size, stride, padding,
        G, C_per_group
    );
    return output;
}
"""

cpp_src = """
torch::Tensor clamp_cuda(torch::Tensor input, float min_val, float max_val);
torch::Tensor conv_group_norm_maxpool_clamp_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int G, int C_per_group);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['clamp_cuda', 'conv_group_norm_maxpool_clamp_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups, scale_shape, maxpool_kernel_size, clamp_min, clamp_max):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.group_norm = nn.GroupNorm(num_groups, out_channels)
        self.scale = nn.Parameter(torch.ones(scale_shape))
        self.maxpool = nn.MaxPool2d(kernel_size=maxpool_kernel_size)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        # Fused Conv + GroupNorm + MaxPool + Clamp
        x = fused_ops.conv_group_norm_maxpool_clamp_cuda(
            x,
            self.maxpool.kernel_size[0],
            self.maxpool.stride[0],
            self.maxpool.padding[0],
            self.group_norm.num_groups,
            self.group_norm.num_channels // self.group_norm.num_groups
        )
        return x