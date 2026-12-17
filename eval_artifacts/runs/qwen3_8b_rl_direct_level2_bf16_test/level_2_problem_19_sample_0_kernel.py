import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + GELU + GroupNorm
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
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
    v = warp_reduce_max((lane_id < num_warps) ? shm[lane_id] : -INFINITY);
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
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
    v = warp_reduce_sum((lane_id < num_warps) ? shm[lane_id] : 0.0f);
    return v;
}

__global__ void conv_transpose_gelu_groupnorm_kernel(
    const float* input, float* output,
    int batch_size, int in_channels, int height_in, int width_in,
    int out_channels, int height_out, int width_out,
    int kernel_size, int stride, int groups,
    int num_groups, float eps
) {
    const int n = blockIdx.x;
    const int c = blockIdx.y;
    const int h = blockIdx.z;

    const int c_per_group = out_channels / num_groups;
    const int group_idx = c / c_per_group;
    const int c_in_group = c % c_per_group;

    const int input_offset = n * in_channels * height_in * width_in + c_in_group * height_in * width_in;
    const int output_offset = n * out_channels * height_out * width_out + c * height_out * width_out;

    float max_val = -INFINITY;
    float sum_val = 0.0f;

    for (int w_in = 0; w_in < kernel_size; ++w_in) {
        const int w_out = w_in / stride;
        const int w_in_start = w_in % stride;
        const int input_w_start = h * stride + w_out * stride - w_in_start;
        if (input_w_start < 0 || input_w_start >= height_in) continue;

        for (int h_in = 0; h_in < kernel_size; ++h_in) {
            const int h_out = h_in / stride;
            const int h_in_start = h * stride + h_out * stride - h_in_start;
            if (h_in_start < 0 || h_in_start >= height_in) continue;

            const int input_idx = input_offset + h_in_start * width_in + w_in_start;
            const float val = input[input_idx];
            max_val = fmaxf(max_val, val);
            sum_val += val;
        }
    }

    const float mean = sum_val / kernel_size;
    const float var = (block_reduce_sum((val - mean) * (val - mean)) / kernel_size) + 1e-5f;
    const float inv_std = rsqrtf(var);

    for (int w_in = 0; w_in < kernel_size; ++w_in) {
        const int w_out = w_in / stride;
        const int w_in_start = w_in % stride;
        const int input_w_start = h * stride + w_out * stride - w_in_start;
        if (input_w_start < 0 || input_w_start >= height_in) continue;

        for (int h_in = 0; h_in < kernel_size; ++h_in) {
            const int h_out = h_in / stride;
            const int h_in_start = h * stride + h_out * stride - h_in_start;
            if (h_in_start < 0 || h_in_start >= height_in) continue;

            const int input_idx = input_offset + h_in_start * width_in + w_in_start;
            const float val = input[input_idx];
            const float gelu = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));
            const float normalized = (gelu - mean) * inv_std;
            const int output_idx = output_offset + h_out * width_out + w_out;
            output[output_idx] = normalized;
        }
    }
}

torch::Tensor conv_transpose_gelu_groupnorm_cuda(
    torch::Tensor input, int kernel_size, int stride, int groups,
    int num_groups, float eps
) {
    const int batch_size = input.size(0);
    const int in_channels = input.size(1);
    const int height_in = input.size(2);
    const int width_in = input.size(3);

    const int out_channels = in_channels;
    const int height_out = height_in * stride;
    const int width_out = width_in * stride;

    torch::Tensor output = torch::empty({batch_size, out_channels, height_out, width_out}, input.options());

    const dim3 grid(batch_size, out_channels, height_in);
    const dim3 block(256);

    conv_transpose_gelu_groupnorm_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size, in_channels, height_in, width_in,
        out_channels, height_out, width_out,
        kernel_size, stride, groups,
        num_groups, eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_gelu_groupnorm_cuda(torch::Tensor input, int kernel_size, int stride, int groups, int num_groups, float eps);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_gelu_groupnorm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, groups, num_groups):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride)
        self.group_norm = nn.GroupNorm(num_groups=num_groups, num_channels=out_channels)

    def forward(self, x):
        return conv_ext.conv_transpose_gelu_groupnorm_cuda(
            x, self.conv_transpose.kernel_size[0], self.conv_transpose.stride[0],
            self.conv_transpose.groups, self.group_norm.num_groups, self.group_norm.eps
        )