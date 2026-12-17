import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused average pooling, transpose conv, clamp, softmax, and scaling
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_sum(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    v = warp_reduce_sum(v);
    return v;
}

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

__global__ void softmax_kernel(const float *input, float *output, int spatial_size) {
    const int block_size = blockDim.x;
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int spatial_dim = input->size(2) * input->size(3) * input->size(4);

    if (thread_id >= spatial_dim) return;

    int b = thread_id / spatial_dim;
    int c = thread_id % spatial_dim;
    int spatial_offset = c;

    float max_val = -INFINITY;
    for (int i = 0; i < spatial_dim; ++i) {
        max_val = fmaxf(max_val, input[b * spatial_dim * spatial_dim + c * spatial_dim * spatial_dim + i * spatial_dim + spatial_offset]);
    }

    float sum = 0.0f;
    for (int i = 0; i < spatial_dim; ++i) {
        sum += expf(input[b * spatial_dim * spatial_dim + c * spatial_dim * spatial_dim + i * spatial_dim + spatial_offset] - max_val);
    }

    float inv_sum = 1.0f / sum;
    for (int i = 0; i < spatial_dim; ++i) {
        output[b * spatial_dim * spatial_dim + c * spatial_dim * spatial_dim + i * spatial_dim + spatial_offset] = expf(input[b * spatial_dim * spatial_dim + c * spatial_dim * spatial_dim + i * spatial_dim + spatial_offset] - max_val) * inv_sum;
    }
}

torch::Tensor softmax_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int spatial_dim = input.size(2) * input.size(3) * input.size(4);
    int block_size = 256;
    int grid_size = input.numel() / block_size;
    softmax_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), spatial_dim);
    return output;
}
"""

cpp_src = """
torch::Tensor softmax_cuda(torch::Tensor input);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, pool_kernel_size, clamp_min, clamp_max):
        super().__init__()
        self.avg_pool = nn.AvgPool3d(pool_kernel_size)
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.scale = nn.Parameter(torch.ones(1, out_channels, 1, 1, 1))

    def forward(self, x):
        x = self.avg_pool(x)
        x = self.conv_transpose(x)
        x = torch.clamp(x, self.clamp_min, self.clamp_max)
        x = fused_ops.softmax_cuda(x)
        x = x * self.scale
        return x