import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Swish, GroupNorm, and HardSwish
source = """
#include <torch/extension.h>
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

__global__ void fused_swish_groupnorm_hardswish_kernel(
    const float* input,
    float* output,
    const float* gamma,
    const float* beta,
    int N, int C, int D, int H, int W,
    int kernel_size_d, int kernel_size_h, int kernel_size_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int groups, float eps
) {
    const int n = blockIdx.x;
    const int c = blockIdx.y;
    const int d = blockIdx.z;

    const int num_elements = H * W;
    const int tid = threadIdx.x;

    float sum = 0.0f;
    float max_val = -INFINITY;

    for (int i = tid; i < num_elements; i += blockDim.x) {
        const int h = i / W;
        const int w = i % W;

        const int input_d = d * stride_d - padding_d;
        const int input_h = h * stride_h - padding_h;
        const int input_w = w * stride_w - padding_w;

        const int input_idx = n * C * D * H * W +
                             c * D * H * W +
                             input_d * H * W +
                             input_h * W +
                             input_w;

        const float val = input[input_idx];
        sum += val;
        max_val = fmaxf(max_val, val);
    }

    sum = block_reduce_sum(sum);
    max_val = block_reduce_max(max_val);

    const float mean = sum / num_elements;
    const float var = block_reduce_sum((tid < num_elements) ? (input[tid] - mean) * (input[tid] - mean) : 0.0f) / num_elements;
    const float inv_std = rsqrtf(var + eps);

    const float gamma_val = gamma[c];
    const float beta_val = beta[c];

    for (int i = tid; i < num_elements; i += blockDim.x) {
        const int h = i / W;
        const int w = i % W;

        const int input_d = d * stride_d - padding_d;
        const int input_h = h * stride_h - padding_h;
        const int input_w = w * stride_w - padding_w;

        const int input_idx = n * C * D * H * W +
                             c * D * H * W +
                             input_d * H * W +
                             input_h * W +
                             input_w;

        const float val = input[input_idx];
        const float normalized = (val - mean) * inv_std;
        const float swish = normalized * sigmoid(normalized);
        const float hardswish = swish + 3.0f;
        const float clamped = fminf(fmaxf(hardswish, 0.0f), 6.0f);
        const float output_val = (gamma_val * clamped + beta_val) * swish;

        output[input_idx] = output_val;
    }
}

torch::Tensor fused_swish_groupnorm_hardswish_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    int kernel_size_d,
    int kernel_size_h,
    int kernel_size_w,
    int stride_d,
    int stride_h,
    int stride_w,
    int padding_d,
    int padding_h,
    int padding_w,
    int groups,
    float eps
) {
    const int N = input.size(0);
    const int C = input.size(1);
    const int D = input.size(2);
    const int H = input.size(3);
    const int W = input.size(4);

    const int num_blocks = N * C * D;
    const int threads_per_block = 256;

    auto output = torch::empty_like(input);

    fused_swish_groupnorm_hardswish_kernel<<<num_blocks, threads_per_block>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        gamma.const_data_ptr<float>(),
        beta.const_data_ptr<float>(),
        N, C, D, H, W,
        kernel_size_d, kernel_size_h, kernel_size_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        groups, eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_swish_groupnorm_hardswish_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    int kernel_size_d,
    int kernel_size_h,
    int kernel_size_w,
    int stride_d,
    int stride_h,
    int stride_w,
    int padding_d,
    int padding_h,
    int padding_w,
    int groups,
    float eps
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_swish_groupnorm_hardswish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, groups, eps, bias=True):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        self.group_norm = nn.GroupNorm(num_groups=groups, num_channels=out_channels, eps=eps)

    def forward(self, x):
        kernel_size_d = self.conv_transpose.kernel_size[0]
        kernel_size_h = self.conv_transpose.kernel_size[1]
        kernel_size_w = self.conv_transpose.kernel_size[2]
        stride_d = self.conv_transpose.stride[0]
        stride_h = self.conv_transpose.stride[1]
        stride_w = self.conv_transpose.stride[2]
        padding_d = self.conv_transpose.padding[0]
        padding_h = self.conv_transpose.padding[1]
        padding_w = self.conv_transpose.padding[2]
        groups = self.group_norm.num_groups
        eps = self.group_norm.eps

        return fused_ops.fused_swish_groupnorm_hardswish_cuda(
            x,
            self.group_norm.weight,
            self.group_norm.bias,
            kernel_size_d,
            kernel_size_h,
            kernel_size_w,
            stride_d,
            stride_h,
            stride_w,
            padding_d,
            padding_h,
            padding_w,
            groups,
            eps
        )