import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for ConvTranspose3d, ReLU, and GroupNorm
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

__global__ void conv_transpose_relu_group_norm_kernel(
    const float* input, float* output,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_size, int stride, int padding, int groups,
    const float* gamma, const float* beta, float eps
) {
    int n = blockIdx.x / groups;
    int g = blockIdx.x % groups;
    int C_out_per_group = C_out / groups;
    int C_in_per_group = C_in / groups;

    int c_out = g * C_out_per_group + threadIdx.x;
    if (c_out >= C_out) return;

    int c_in = c_out * C_in_per_group;
    int D_start = n * D_out * H_out * W_out + g * C_out_per_group * H_out * W_out + c_out * H_out * W_out;
    int H_start = blockIdx.y;
    int W_start = blockIdx.z;

    float sum = 0.0f;
    for (int d = 0; d < kernel_size; ++d) {
        int D_in_idx = D_start + d * H_out * W_out;
        for (int h = 0; h < kernel_size; ++h) {
            int H_in_idx = H_start + h * W_out;
            for (int w = 0; w < kernel_size; ++w) {
                int W_in_idx = W_start + w;
                sum += input[D_in_idx + H_in_idx * W_in + W_in_idx];
            }
        }
    }

    float max_val = block_reduce_max(sum);
    float sum_sq = block_reduce_sum(sum * sum) / kernel_size;
    float var = sum_sq - max_val * max_val;
    float inv_std = rsqrtf(var + eps);

    for (int d = 0; d < kernel_size; ++d) {
        int D_in_idx = D_start + d * H_out * W_out;
        for (int h = 0; h < kernel_size; ++h) {
            int H_in_idx = H_start + h * W_out;
            for (int w = 0; w < kernel_size; ++w) {
                int W_in_idx = W_start + w;
                float val = input[D_in_idx + H_in_idx * W_in + W_in_idx];
                val = fmaxf(val, max_val);
                val = (val - max_val) * inv_std;
                val = val * gamma[c_out] + beta[c_out];
                output[D_in_idx + H_in_idx * W_in + W_in_idx] = val;
            }
        }
    }
}

torch::Tensor conv_transpose_relu_group_norm_cuda(
    torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, float eps,
    int kernel_size, int stride, int padding, int groups
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = gamma.size(0);
    int D_out = (D_in - 1) * stride + kernel_size - 2 * padding;
    int H_out = (H_in - 1) * stride + kernel_size - 2 * padding;
    int W_out = (W_in - 1) * stride + kernel_size - 2 * padding;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int total_blocks = N * groups;
    dim3 grid(total_blocks, D_out, W_out);

    int C_out_per_group = C_out / groups;
    int C_in_per_group = C_in / groups;

    conv_transpose_relu_group_norm_kernel<<<grid, C_out_per_group>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        C_out_per_group, C_in_per_group,
        kernel_size, stride, padding, groups,
        gamma.const_data_ptr<float>(),
        beta.const_data_ptr<float>(),
        eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_relu_group_norm_cuda(
    torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, float eps,
    int kernel_size, int stride, int padding, int groups
);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_relu_group_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, groups, bias=False):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, bias=bias)
        self.relu = nn.ReLU()
        self.group_norm = nn.GroupNorm(num_groups=groups, num_channels=out_channels)

    def forward(self, x):
        return conv_ext.conv_transpose_relu_group_norm_cuda(
            x,
            self.group_norm.weight,
            self.group_norm.bias,
            self.group_norm.eps,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0],
            self.group_norm.num_groups
        )