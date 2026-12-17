import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused ConvTranspose + GELU + GroupNorm
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDACachingAllocator.h>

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
    const float* weight, const float* bias,
    int M, int C, int H, int W,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int groups, int num_groups
) {
    const int n = blockIdx.x;
    const int c = blockIdx.y;
    const int hw = blockIdx.z;
    const int h = hw / W;
    const int w = hw % W;

    const int group_idx = c / num_groups;
    const int group_size = C / num_groups;
    const int group_c_start = group_idx * group_size;
    const int group_c_end = group_c_start + group_size;

    float max_val = -INFINITY;
    float sum_val = 0.0f;
    float sum_sq = 0.0f;

    for (int g = group_c_start; g < group_c_end; ++g) {
        const int input_idx = n * C * H * W + g * H * W + h * W + w;
        const float val = input[input_idx] * weight[g];
        const float gelu = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));
        const float bias_val = bias[g];

        sum_val += val;
        sum_sq += val * val;
        max_val = fmaxf(max_val, val);
    }

    float mean = sum_val / group_size;
    float var = (sum_sq / group_size) - (mean * mean);
    const float inv_std = rsqrtf(var + 1e-8);

    for (int g = group_c_start; g < group_c_end; ++g) {
        const int input_idx = n * C * H * W + g * H * W + h * W + w;
        const float val = input[input_idx] * weight[g];
        const float gelu = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));
        const float bias_val = bias[g];

        const float normalized = (gelu - mean) * inv_std;
        output[n * C * H * W + g * H * W + h * W + w] = normalized * bias_val;
    }
}

torch::Tensor conv_transpose_gelu_groupnorm_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_h, int kernel_w, int stride_h, int stride_w, int groups, int num_groups
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D");
    TORCH_CHECK(weight.dim() == 1, "Weight must be 1D");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D");

    const int M = input.size(0);
    const int C = input.size(1);
    const int H = input.size(2);
    const int W = input.size(3);

    const int H_out = (H - 1) * stride_h + kernel_h;
    const int W_out = (W - 1) * stride_w + kernel_w;

    torch::Tensor output = torch::empty({M, C, H_out, W_out}, input.options());

    const dim3 block(256);
    const dim3 grid(M, C, H_out * W_out);

    conv_transpose_gelu_groupnorm_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        M, C, H, W,
        kernel_h, kernel_w,
        stride_h, stride_w,
        groups, num_groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_gelu_groupnorm_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_h, int kernel_w, int stride_h, int stride_w, int groups, int num_groups
);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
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
        return fused_ops.conv_transpose_gelu_groupnorm_cuda(
            x, 
            self.conv_transpose.weight, 
            self.conv_transpose.bias,
            self.conv_transpose.kernel_size[0], 
            self.conv_transpose.kernel_size[1], 
            self.conv_transpose.stride[0], 
            self.conv_transpose.stride[1], 
            self.conv_transpose.groups, 
            self.group_norm.num_groups
        )