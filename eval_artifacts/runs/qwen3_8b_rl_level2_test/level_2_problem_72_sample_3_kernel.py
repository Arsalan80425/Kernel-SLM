import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused transposed conv, batch norm, and avg pooling
source = """
#include <torch/extension.h>
#include <cmath>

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

__global__ void fused_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    const float* __restrict__ running_mean,
    const float* __restrict__ running_var,
    const float* __restrict__ num_batches_tracked,
    float* __restrict__ output,
    int stride,
    int kernel_size,
    int padding,
    int batch_size,
    int in_channels,
    int out_channels,
    int D_in,
    int H_in,
    int W_in,
    int D_out,
    int H_out,
    int W_out
) {
    const int tid = threadIdx.x;
    const int n = blockIdx.x / (out_channels * D_out * H_out * W_out);
    const int c = (blockIdx.x % (out_channels * D_out * H_out * W_out)) / (D_out * H_out * W_out);
    const int d = (blockIdx.x % (D_out * H_out * W_out)) / (H_out * W_out);
    const int h = (blockIdx.x % (H_out * W_out)) / W_out;
    const int w = blockIdx.x % W_out;

    const int input_offset = n * in_channels * D_in * H_in * W_in + c * D_in * H_in * W_in;
    const int output_offset = n * out_channels * D_out * H_out * W_out + c * D_out * H_out * W_out + d * H_out * W_out + h * W_out + w;

    const int kernel_size_3d = kernel_size * kernel_size * kernel_size;
    const int kernel_size_1d = kernel_size * kernel_size;

    float max_val = -INFINITY;
    float sum_val = 0.0f;

    for (int k = tid; k < kernel_size_3d; k += blockDim.x) {
        const int kd = k / kernel_size_1d;
        const int khw = k % kernel_size_1d;
        const int kw = khw / kernel_size;
        const int kh = khw % kernel_size;

        const int d_in = d * stride - padding + kd;
        const int h_in = h * stride - padding + kh;
        const int w_in = w * stride - padding + kw;

        if (d_in >= 0 && d_in < D_in && h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
            const int input_idx = input_offset + d_in * H_in * W_in + h_in * W_in + w_in;
            max_val = fmaxf(max_val, input[input_idx]);
            sum_val += input[input_idx];
        }
    }

    max_val = block_reduce_max(max_val);
    sum_val = block_reduce_sum(sum_val);

    const float max_val_final = max_val;
    const float sum_val_final = sum_val;
    const float mean = sum_val_final / kernel_size_3d;
    const float variance = (sum_val_final * sum_val_final) / kernel_size_3d - mean * mean;

    const float inv_std = rsqrtf(variance + 1e-5f);

    const float weight_idx = c * kernel_size_3d;
    const float bias_idx = c;

    const float sum_weight = block_reduce_sum(weight[weight_idx]);
    const float sum_bias = block_reduce_sum(bias[bias_idx]);

    const float total_weight = sum_weight;
    const float total_bias = sum_bias;

    const float weight_final = total_weight / kernel_size_3d;
    const float bias_final = total_bias / kernel_size_3d;

    const float x = (max_val_final - mean) * inv_std;

    const float output_val = x * weight_final + bias_final;

    output[output_offset] = output_val;
}

torch::Tensor fused_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor num_batches_tracked,
    int stride,
    int kernel_size,
    int padding
) {
    const int batch_size = input.size(0);
    const int in_channels = input.size(1);
    const int D_in = input.size(2);
    const int H_in = input.size(3);
    const int W_in = input.size(4);

    const int out_channels = weight.size(0);
    const int D_out = (D_in + 2 * padding - kernel_size) / stride + 1;
    const int H_out = (H_in + 2 * padding - kernel_size) / stride + 1;
    const int W_out = (W_in + 2 * padding - kernel_size) / stride + 1;

    torch::Tensor output = torch::empty({batch_size, out_channels, D_out, H_out, W_out}, input.options());

    const int total_blocks = batch_size * out_channels * D_out * H_out * W_out;
    const int threads_per_block = 256;

    fused_kernel<<<total_blocks, threads_per_block>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        num_batches_tracked.data_ptr<float>(),
        output.data_ptr<float>(),
        stride,
        kernel_size,
        padding,
        batch_size,
        in_channels,
        out_channels,
        D_in,
        H_in,
        W_in,
        D_out,
        H_out,
        W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor running_mean, torch::Tensor running_var, torch::Tensor num_batches_tracked, int stride, int kernel_size, int padding);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.batch_norm = nn.BatchNorm3d(out_channels)
        self.avg_pool1 = nn.AvgPool3d(kernel_size=2)
        self.avg_pool2 = nn.AvgPool3d(kernel_size=2)

    def forward(self, x):
        return fused_ops.fused_cuda(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias,
            self.batch_norm.running_mean,
            self.batch_norm.running_var,
            self.batch_norm.num_batches_tracked,
            self.conv_transpose.stride[0],
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.padding[0]
        )