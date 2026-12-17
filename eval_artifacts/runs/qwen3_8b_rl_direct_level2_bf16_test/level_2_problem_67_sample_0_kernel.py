import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused ConvTranspose + GELU + AdaptiveAvgPool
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

__global__ void fused_conv_gelu_avgpool_kernel(
    const float* input,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int input_height,
    int input_width,
    int kernel_size,
    int stride,
    int padding
) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    int input_h = input_height;
    int input_w = input_width;

    int output_h = (input_h + 2 * padding - kernel_size) / stride + 1;
    int output_w = (input_w + 2 * padding - kernel_size) / stride + 1;

    float max_val = -INFINITY;
    float sum_val = 0.0f;

    for (int h = 0; h < output_h; ++h) {
        for (int w = 0; w < output_w; ++w) {
            int start_h = h * stride - padding;
            int start_w = w * stride - padding;
            int end_h = start_h + kernel_size;
            int end_w = start_w + kernel_size;

            start_h = max(start_h, 0);
            end_h = min(end_h, input_h);
            start_w = max(start_w, 0);
            end_w = min(end_w, input_w);

            int num_elements = (end_h - start_h) * (end_w - start_w);
            sum_val = 0.0f;

            for (int i = start_h; i < end_h; ++i) {
                for (int j = start_w; j < end_w; ++j) {
                    int idx = batch_idx * in_channels * input_h * input_w +
                              threadIdx.y * input_h * input_w +
                              i * input_w + j;
                    sum_val += input[idx];
                }
            }

            max_val = block_reduce_max(max_val);
            sum_val = block_reduce_sum(sum_val);

            float mean = sum_val / num_elements;
            float gelu = mean * 0.5f * (1.0f + tanhf(0.7978845608f * (mean + 0.044715f * mean * mean * mean)));
            output[batch_idx * out_channels + threadIdx.y] = gelu;
        }
    }
}

torch::Tensor fused_conv_gelu_avgpool_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);
    int out_channels = in_channels;

    auto output = torch::empty({batch_size, out_channels}, input.options());

    int output_h = (input_height + 2 * padding - kernel_size) / stride + 1;
    int output_w = (input_width + 2 * padding - kernel_size) / stride + 1;

    dim3 grid(batch_size);
    dim3 block(out_channels, 1);

    fused_conv_gelu_avgpool_kernel<<<grid, block>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        input_height,
        input_width,
        kernel_size,
        stride,
        padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_gelu_avgpool_cuda(torch::Tensor input, int kernel_size, int stride, int padding);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_gelu_avgpool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return fused_ops.fused_conv_gelu_avgpool_cuda(x, self.conv.kernel_size[0], self.conv.stride[0], self.conv.padding[0])