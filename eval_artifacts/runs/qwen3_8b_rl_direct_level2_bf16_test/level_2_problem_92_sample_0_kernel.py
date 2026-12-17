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

__global__ void fused_ops_kernel(
    const float* input,
    float* output,
    int N, int C, int H, int W,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int dilation_h, int dilation_w,
    int groups,
    float eps
) {
    const int n = blockIdx.x;
    const int c = blockIdx.y;
    const int h_out = blockIdx.z;
    const int w_out = threadIdx.x;

    const int input_offset = n * C * H * W + c * H * W;
    const int output_offset = n * C * H_out * W_out + c * H_out * W_out;

    const int kernel_size = kernel_h * kernel_w;
    float sum = 0.0f;

    for (int i = 0; i < kernel_h; ++i) {
        const int h_start = h_out * stride_h - padding_h + i * dilation_h;
        if (h_start < 0 || h_start >= H) continue;

        for (int j = 0; j < kernel_w; ++j) {
            const int w_start = w_out * stride_w - padding_w + j * dilation_w;
            if (w_start < 0 || w_start >= W) continue;

            const int input_idx = input_offset + h_start * W + w_start;
            sum += input[input_idx];
        }
    }

    const float max_val = block_reduce_max(sum);
    const float sum_exp = block_reduce_sum(expf(max_val - sum));
    output[output_offset] = logf(sum_exp) + max_val;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w,
    int groups,
    float eps
) {
    const int N = input.size(0);
    const int C = input.size(1);
    const int H = input.size(2);
    const int W = input.size(3);

    const int H_out = (H + 2 * padding_h - dilation_h * (kernel_h - 1) - kernel_h) / stride_h + 1;
    const int W_out = (W + 2 * padding_w - dilation_w * (kernel_w - 1) - kernel_w) / stride_w + 1;

    torch::Tensor output = torch::empty({N, C, H_out, W_out}, input.options());

    const dim3 grid(N, C, H_out);
    const dim3 block(W_out);

    fused_ops_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, H, W,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        dilation_h, dilation_w,
        groups,
        eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w, int dilation_h, int dilation_w, int groups, float eps);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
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
        kernel_h = self.conv.kernel_size[0]
        kernel_w = self.conv.kernel_size[1]
        stride_h = self.conv.stride[0]
        stride_w = self.conv.stride[1]
        padding_h = self.conv.padding[0]
        padding_w = self.conv.padding[1]
        dilation_h = self.conv.dilation[0]
        dilation_w = self.conv.dilation[1]
        groups = self.group_norm.num_groups
        eps = self.group_norm.eps

        x_conv = self.conv(x)
        x_norm = self.group_norm(x_conv)
        x_tanh = self.tanh(x_norm)
        x_hard_swish = self.hard_swish(x_tanh)
        x_res = x_conv + x_hard_swish
        x_logsumexp = fused_ops.fused_ops_cuda(x_res, kernel_h, kernel_w, stride_h, stride_w, padding_h, padding_w, dilation_h, dilation_w, groups, eps)
        return x_logsumexp