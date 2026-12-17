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
    v = (lane_id < num_warps) ? shm[lane_id] : -INFINITY;
    v = warp_reduce_max(v);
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
    v = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    v = warp_reduce_sum(v);
    return v;
}

__global__ void conv_transpose_gelu_groupnorm_kernel(
    const float* input, float* output,
    int N, int C, int H, int W,
    int kernel_size, int stride,
    int num_groups, int group_size,
    float eps
) {
    const int n = blockIdx.x;
    const int c = blockIdx.y;
    const int h_out = blockIdx.z;

    const int group_idx = c / num_groups;
    const int group_c_start = group_idx * num_groups;
    const int group_c_end = group_c_start + num_groups;

    const int input_stride_n = 1;
    const int input_stride_c = H * W;
    const int input_stride_h = W;
    const int input_stride_w = 1;

    const int output_stride_n = 1;
    const int output_stride_c = H * W;
    const int output_stride_h = W;
    const int output_stride_w = 1;

    const int h_in_start = h_out * stride - kernel_size / 2;
    const int h_in_end = h_in_start + kernel_size;

    float max_val = -INFINITY;
    float sum_val = 0.0f;

    for (int h_in = h_in_start; h_in < h_in_end; ++h_in) {
        if (h_in < 0 || h_in >= H) continue;

        const int input_offset = n * input_stride_n + (c * input_stride_c) + h_in * input_stride_h;
        const float* input_ptr = input + input_offset;

        float current_max = -INFINITY;
        float current_sum = 0.0f;

        for (int w_in = 0; w_in < kernel_size; ++w_in) {
            const int w_in_clamped = min(max(w_in, 0), W - 1);
            const float val = input_ptr[w_in_clamped];
            current_max = fmaxf(current_max, val);
            current_sum += val;
        }

        max_val = fmaxf(max_val, current_max);
        sum_val += current_sum;
    }

    const float mean = sum_val / kernel_size;
    const float var = (block_reduce_sum((max_val - mean) * (max_val - mean)) / kernel_size) + 1e-5f;
    const float inv_std = rsqrtf(var);

    const int output_offset = n * output_stride_n + (c * output_stride_c) + h_out * output_stride_h;
    float* output_ptr = output + output_offset;

    for (int h_in = h_in_start; h_in < h_in_end; ++h_in) {
        if (h_in < 0 || h_in >= H) continue;

        const int input_offset = n * input_stride_n + (c * input_stride_c) + h_in * input_stride_h;
        const float* input_ptr = input + input_offset;

        float current_sum = 0.0f;

        for (int w_in = 0; w_in < kernel_size; ++w_in) {
            const int w_in_clamped = min(max(w_in, 0), W - 1);
            const float val = input_ptr[w_in_clamped];
            current_sum += val;
        }

        const float normalized = (current_sum / kernel_size - mean) * inv_std;
        const float gelu = 0.5f * normalized * (1.0f + tanhf(0.7978845608f * (normalized + 0.044715f * normalized * normalized * normalized)));

        for (int g = group_c_start; g < group_c_end; ++g) {
            const int output_offset_g = n * output_stride_n + (g * output_stride_c) + h_out * output_stride_h;
            output_ptr[output_offset_g] = gelu;
        }
    }
}

torch::Tensor conv_transpose_gelu_groupnorm_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int num_groups,
    int group_size,
    float eps
) {
    const int N = input.size(0);
    const int C = input.size(1);
    const int H = input.size(2);
    const int W = input.size(3);

    const int H_out = (H - 1) * stride + kernel_size;
    const int W_out = (W - 1) * stride + kernel_size;

    auto output = torch::empty({N, C, H_out, W_out}, input.options());

    const dim3 grid(N, C, H_out);
    const dim3 block(256);

    conv_transpose_gelu_groupnorm_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W,
        kernel_size, stride,
        num_groups, group_size,
        eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_gelu_groupnorm_cuda(torch::Tensor input, int kernel_size, int stride, int num_groups, int group_size, float eps);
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
            x,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.group_norm.num_groups,
            self.group_norm.num_channels // self.group_norm.num_groups,
            self.group_norm.eps
        )