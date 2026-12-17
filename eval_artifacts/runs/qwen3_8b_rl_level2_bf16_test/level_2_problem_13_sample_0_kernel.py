import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d, Mean Pooling, Bias Add, Softmax, Tanh, and Scaling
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

__global__ void fused_conv_transpose_mean_add_bias_softmax_tanh_scale_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int N, int C, int D, int H, int W, int kernel_size,
    int stride, int padding, float scaling_factor
) {
    int n = blockIdx.x;
    int c = blockIdx.y;
    int threads_per_block = 256;
    int tid = threadIdx.x;
    int num_elements = D * H * W;

    float sum = 0.0f;
    for (int i = tid; i < num_elements; i += threads_per_block) {
        int d = i / (H * W);
        int hw = i % (H * W);
        int h = hw / W;
        int w = hw % W;
        int input_d = d - padding;
        int input_h = h - padding;
        int input_w = w - padding;
        int input_n = n;
        int input_c = c;

        if (input_d >= 0 && input_d < D && input_h >= 0 && input_h < H && input_w >= 0 && input_w < W) {
            int output_d = input_d * stride + kernel_size / 2;
            int output_h = input_h * stride + kernel_size / 2;
            int output_w = input_w * stride + kernel_size / 2;

            if (output_d >= 0 && output_d < D && output_h >= 0 && output_h < H && output_w >= 0 && output_w < W) {
                int input_offset = input_n * C * D * H * W + input_c * D * H * W + input_d * H * W + input_h * W + input_w;
                int weight_offset = input_c * kernel_size * kernel_size * kernel_size + input_d * kernel_size * kernel_size + input_h * kernel_size + input_w;
                float val = input[input_offset] * weight[weight_offset];
                sum += val;
            }
        }
    }

    float max_val = block_reduce_max(sum);
    float sum_exp = block_reduce_sum(expf(max_val - sum));
    float inv_sum_exp = 1.0f / sum_exp;
    float val = expf(max_val - sum) * inv_sum_exp * bias[c] * scaling_factor;

    if (tid == 0) {
        output[n * C + c] = val;
    }
}

torch::Tensor fused_conv_transpose_mean_add_bias_softmax_tanh_scale_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding, float scaling_factor
) {
    auto output = torch::empty({input.size(0), bias.size(0)}, input.options());
    int N = input.size(0);
    int C = bias.size(0);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    dim3 grid(N, C);
    dim3 block(256);

    fused_conv_transpose_mean_add_bias_softmax_tanh_scale_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, D, H, W, kernel_size,
        stride, padding, scaling_factor
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_mean_add_bias_softmax_tanh_scale_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding, float scaling_factor
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_mean_add_bias_softmax_tanh_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scaling_factor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(1, out_channels, 1, 1, 1))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_conv_transpose_mean_add_bias_softmax_tanh_scale_cuda(
            x, self.conv_transpose.weight, self.bias,
            self.conv_transpose.kernel_size[0], self.conv_transpose.stride[0], self.conv_transpose.padding[0],
            self.scaling_factor
        )