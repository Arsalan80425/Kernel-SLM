import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d + Swish + GroupNorm + HardSwish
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

__global__ void conv_transpose_swish_groupnorm_hardswish_kernel(
    const float* input,
    float* output,
    int N, int C, int D, int H, int W,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int groups, float eps,
    int output_d, int output_h, int output_w
) {
    const int n = blockIdx.x;
    const int c = blockIdx.y;
    const int d = blockIdx.z;

    const int input_offset = n * C * D * H * W + c * D * H * W;
    const int output_offset = n * C * output_d * output_h * output_w + c * output_d * output_h * output_w;

    const int total_elements = output_d * output_h * output_w;
    const int tid = threadIdx.x;

    float max_val = -INFINITY;
    float sum_val = 0.0f;

    for (int i = tid; i < total_elements; i += blockDim.x) {
        const int ow = i % output_w;
        const int oh = (i / output_w) % output_h;
        const int od = i / (output_h * output_w);

        const int id = od * stride_d - padding_d;
        const int ih = oh * stride_h - padding_h;
        const int iw = ow * stride_w - padding_w;

        if (id >= 0 && id < D && ih >= 0 && ih < H && iw >= 0 && iw < W) {
            const float val = input[input_offset + id * H * W + ih * W + iw];
            max_val = fmaxf(max_val, val);
            sum_val += val;
        }
    }

    max_val = block_reduce_max(max_val);
    sum_val = block_reduce_sum(sum_val);

    const float mean = sum_val / total_elements;
    const float var = block_reduce_sum((tid < total_elements) ? (input[input_offset + id * H * W + ih * W + iw] - mean) * (input[input_offset + id * H * W + ih * W + iw] - mean) : 0.0f) / total_elements;
    const float inv_std = rsqrtf(var + eps);

    for (int i = tid; i < total_elements; i += blockDim.x) {
        const int ow = i % output_w;
        const int oh = (i / output_w) % output_h;
        const int od = i / (output_h * output_w);

        const int id = od * stride_d - padding_d;
        const int ih = oh * stride_h - padding_h;
        const int iw = ow * stride_w - padding_w;

        float val = -INFINITY;
        if (id >= 0 && id < D && ih >= 0 && ih < H && iw >= 0 && iw < W) {
            val = input[input_offset + id * H * W + ih * W + iw];
        }

        val = fmaxf(0.0f, fminf(6.0f, (val - mean) * inv_std));
        val = val * (val + 3.0f) / 6.0f;
        output[output_offset + i] = val;
    }
}

torch::Tensor conv_transpose_swish_groupnorm_hardswish_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int groups,
    float eps
) {
    const int N = input.size(0);
    const int C = input.size(1);
    const int D = input.size(2);
    const int H = input.size(3);
    const int W = input.size(4);

    const int output_d = (D - 1) * stride + kernel_size - 2 * padding;
    const int output_h = (H - 1) * stride + kernel_size - 2 * padding;
    const int output_w = (W - 1) * stride + kernel_size - 2 * padding;

    auto output = torch::empty({N, C, output_d, output_h, output_w}, input.options());

    const dim3 grid(N, C, output_d);
    const dim3 block(256);

    conv_transpose_swish_groupnorm_hardswish_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, D, H, W,
        kernel_size, kernel_size, kernel_size,
        stride, stride, stride,
        padding, padding, padding,
        groups, eps,
        output_d, output_h, output_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_swish_groupnorm_hardswish_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int groups, float eps);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_swish_groupnorm_hardswish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, groups, eps, bias=True):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        self.group_norm = nn.GroupNorm(num_groups=groups, num_channels=out_channels, eps=eps)

    def forward(self, x):
        return conv_ext.conv_transpose_swish_groupnorm_hardswish_cuda(
            x,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0],
            self.group_norm.num_groups,
            self.group_norm.eps
        )