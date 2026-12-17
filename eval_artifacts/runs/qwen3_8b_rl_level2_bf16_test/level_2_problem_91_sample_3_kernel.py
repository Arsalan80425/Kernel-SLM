import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused operations
source = """
#include <torch/extension.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cublasLt.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, mask));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_max(float v) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    v = warp_reduce_max(v);

    if (lane == 0) {
        shared[wid] = v;
    }
    __syncthreads();

    v = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : -INFINITY;
    if (wid == 0) {
        v = warp_reduce_max(v);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    v = warp_reduce_sum(v);

    if (lane == 0) {
        shared[wid] = v;
    }
    __syncthreads();

    v = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0.0f;
    if (wid == 0) {
        v = warp_reduce_sum(v);
    }
    return v;
}

__global__ void fused_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float scaling,
    float* output,
    int batch_size,
    int channels,
    int height,
    int width,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int output_h,
    int output_w,
    int groups
) {
    int n = blockIdx.x / (output_h * output_w);
    int hw = blockIdx.x % (output_h * output_w);
    int h = hw / output_w;
    int w = hw % output_w;

    if (n >= batch_size || h >= output_h || w >= output_w) return;

    int input_h = h * stride_h - kernel_h / 2;
    int input_w = w * stride_w - kernel_w / 2;

    float sum = 0.0f;
    for (int g = 0; g < groups; ++g) {
        int c = g * channels / groups;
        int input_offset = n * channels * height * width + c * height * width + input_h * width + input_w;
        float val = input[input_offset];
        sum += val * weight[c * kernel_h * kernel_w + g];
    }
    sum += bias[n * channels + c];

    float max_val = block_reduce_max(sum);
    float exp_sum = block_reduce_sum(expf(sum - max_val));
    float softmax = expf(sum - max_val) / exp_sum;

    output[n * channels * output_h * output_w + c * output_h * output_w + h * output_w + w] = softmax * scaling;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float scaling) {
    int batch_size = input.size(0);
    int channels = input.size(1);
    int height = input.size(2);
    int width = input.size(3);
    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);
    int output_h = (height + kernel_h - 1) / kernel_h * stride_h;
    int output_w = (width + kernel_w - 1) / kernel_w * stride_w;

    auto output = torch::empty({batch_size, channels, output_h, output_w}, input.options());

    int num_blocks = batch_size * output_h * output_w;
    int threads_per_block = 256;

    fused_kernel<<<num_blocks, threads_per_block>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        scaling,
        output.data_ptr<float>(),
        batch_size,
        channels,
        height,
        width,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        output_h,
        output_w,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float scaling);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape, scaling_factor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_ops_cuda(x, self.conv_transpose.weight, self.bias, self.scaling_factor)