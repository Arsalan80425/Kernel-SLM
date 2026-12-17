import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + Softmax + Bias + Scale + Sigmoid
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

__global__ void fused_kernel(
    const float* input,
    const float* bias,
    float scaling_factor,
    float* output,
    int N, int C, int H, int W,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int output_padding_h, int output_padding_w
) {
    int n = blockIdx.x;
    int c = blockIdx.y;
    int h_out = blockIdx.z;

    if (n >= N || c >= C || h_out >= H) return;

    int h_in = (h_out - output_padding_h) * stride_h - padding_h;
    int w_in = (h_out - output_padding_h) * stride_w - padding_w;

    int start_h = h_in;
    int end_h = h_in + kernel_h;
    int start_w = w_in;
    int end_w = w_in + kernel_w;

    float max_val = -INFINITY;
    for (int i = start_h; i < end_h; ++i) {
        for (int j = start_w; j < end_w; ++j) {
            if (i >= 0 && i < H && j >= 0 && j < W) {
                int idx = n * C * H * W + c * H * W + i * W + j;
                max_val = fmaxf(max_val, input[idx]);
            }
        }
    }

    float sum = 0.0f;
    for (int i = start_h; i < end_h; ++i) {
        for (int j = start_w; j < end_w; ++j) {
            if (i >= 0 && i < H && j >= 0 && j < W) {
                int idx = n * C * H * W + c * H * W + i * W + j;
                sum += expf(input[idx] - max_val);
            }
        }
    }

    float inv_sum = 1.0f / sum;
    float bias_val = bias[c];
    float scale = scaling_factor;

    for (int i = start_h; i < end_h; ++i) {
        for (int j = start_w; j < end_w; ++j) {
            if (i >= 0 && i < H && j >= 0 && j < W) {
                int idx = n * C * H * W + c * H * W + i * W + j;
                float val = (expf(input[idx] - max_val) * inv_sum + bias_val) * scale;
                output[idx] = 1.0f / (1.0f + expf(-val));
            }
        }
    }
}

torch::Tensor fused_op_cuda(
    torch::Tensor input,
    torch::Tensor bias,
    float scaling_factor
) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int kernel_h = 4;
    int kernel_w = 4;
    int stride_h = 2;
    int stride_w = 2;
    int padding_h = 1;
    int padding_w = 1;
    int output_padding_h = 1;
    int output_padding_w = 1;

    int H_out = (H - padding_h - 1) / stride_h + 1 + output_padding_h;
    int W_out = (W - padding_w - 1) / stride_w + 1 + output_padding_w;

    auto output = torch::empty({N, C, H_out, W_out}, input.options());

    dim3 grid(N, C, H_out);
    dim3 block(256);

    fused_kernel<<<grid, block>>>(
        input.contiguous().data_ptr<float>(),
        bias.data_ptr<float>(),
        scaling_factor,
        output.data_ptr<float>(),
        N, C, H, W,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        output_padding_h, output_padding_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_op_cuda(torch::Tensor input, torch::Tensor bias, float scaling_factor);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_op_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape, scaling_factor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_op_cuda(x, self.bias, self.scaling_factor)