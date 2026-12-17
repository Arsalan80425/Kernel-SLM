import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused ConvTranspose3d, LayerNorm, GELU, and scaling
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
    v = warp_reduce_max((lane_id < num_warps) ? shm[lane_id] : -INFINITY);
    return v;
}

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
    v = warp_reduce_sum((lane_id < num_warps) ? shm[lane_id] : 0.0f);
    return v;
}

__global__ void conv_transpose_layer_norm_gelu_scale_kernel(
    const float* input, float* output,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    float eps, float scale
) {
    const int batch_idx = blockIdx.x;
    const int output_idx = blockIdx.y * blockDim.x + threadIdx.x;
    const int total_output = N * C_out * D_out * H_out * W_out;
    if (batch_idx >= N || output_idx >= total_output) return;

    const int d_out = output_idx / (H_out * W_out);
    const int hw_idx = output_idx % (H_out * W_out);
    const int h_out = hw_idx / W_out;
    const int w_out = hw_idx % W_out;

    const int d_in_start = d_out * stride_d - padding_d;
    const int h_in_start = h_out * stride_h - padding_h;
    const int w_in_start = w_out * stride_w - padding_w;

    float sum = 0.0f;
    float max_val = -INFINITY;

    for (int kd = 0; kd < kernel_d; ++kd) {
        const int d_in = d_in_start + kd;
        if (d_in < 0 || d_in >= D_in) continue;

        for (int kh = 0; kh < kernel_h; ++kh) {
            const int h_in = h_in_start + kh;
            if (h_in < 0 || h_in >= H_in) continue;

            for (int kw = 0; kw < kernel_w; ++kw) {
                const int w_in = w_in_start + kw;
                if (w_in < 0 || w_in >= W_in) continue;

                const int input_idx = batch_idx * C_in * D_in * H_in * W_in +
                                     (d_in * H_in * W_in + h_in * W_in + w_in) * C_in;
                const float val = input[input_idx];

                max_val = fmaxf(max_val, val);
                sum += val;
            }
        }
    }

    const float mean = sum / (kernel_d * kernel_h * kernel_w);
    const float var = (block_reduce_sum((max_val - mean) * (max_val - mean)) / (kernel_d * kernel_h * kernel_w)) + 1e-5;
    const float inv_std = rsqrtf(var);

    const int output_idx_in = d_out * H_out * W_out + h_out * W_out + w_out;
    const int output_idx_out = batch_idx * C_out * D_out * H_out * W_out +
                               output_idx_in * C_out;

    for (int c_out = 0; c_out < C_out; ++c_out) {
        const float val = (block_reduce_sum((input[output_idx_out + c_out] - mean) * inv_std) + mean) * scale;
        output[output_idx_out + c_out] = val;
    }
}

torch::Tensor conv_transpose_layer_norm_gelu_scale_cuda(
    torch::Tensor input, int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    float eps, float scale
) {
    const int N = input.size(0);
    const int C_in = input.size(1);
    const int D_in = input.size(2);
    const int H_in = input.size(3);
    const int W_in = input.size(4);

    const int kernel_size = kernel_d * kernel_h * kernel_w;
    const int output_D = (D_in + 2 * padding_d - kernel_d) / stride_d + 1;
    const int output_H = (H_in + 2 * padding_h - kernel_h) / stride_h + 1;
    const int output_W = (W_in + 2 * padding_w - kernel_w) / stride_w + 1;
    const int C_out = C_in;

    auto output = torch::empty({N, C_out, output_D, output_H, output_W}, input.options());

    const int total_blocks = N * output_D * output_H * output_W;
    const int threads_per_block = 256;
    const int blocks = (total_blocks + threads_per_block - 1) / threads_per_block;

    conv_transpose_layer_norm_gelu_scale_kernel<<<blocks, threads_per_block>>>(
        input.data_ptr<float>(), output.data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, output_D, output_H, output_W,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        eps, scale
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_layer_norm_gelu_scale_cuda(
    torch::Tensor input, int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    float eps, float scale
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_layer_norm_gelu_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias=True, eps=1e-5, scaling_factor=1.0):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        self.layer_norm = nn.LayerNorm(out_channels, eps=eps)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        kernel_size = self.conv_transpose.kernel_size
        stride = self.conv_transpose.stride
        padding = self.conv_transpose.padding
        eps = self.layer_norm.eps
        scale = self.scaling_factor
        return fused_ops.conv_transpose_layer_norm_gelu_scale_cuda(
            x, kernel_size[0], kernel_size[1], kernel_size[2],
            stride[0], stride[1], stride[2],
            padding[0], padding[1], padding[2],
            eps, scale
        )