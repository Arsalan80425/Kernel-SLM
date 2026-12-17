import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused conv + GELU + AdaptiveAvgPool2d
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
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_max(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = (lane_id < num_warps) ? shm[lane_id] : -INFINITY;
    v = warp_reduce_max(v);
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
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_sum(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    v = warp_reduce_sum(v);
    return v;
}

__global__ void conv_gelu_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int M, int C_in, int H_in, int W_in,
    int kernel_size,
    int stride, int padding, int dilation) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = M * C_in;
    if (idx >= total_elements) return;

    int batch_idx = idx / C_in;
    int channel_idx = idx % C_in;

    float sum = 0.0f;
    for (int i = 0; i < kernel_size; ++i) {
        int h_start = (batch_idx * H_in + i) * stride + padding;
        int w_start = (channel_idx * W_in + i) * stride + padding;
        if (h_start >= H_in || w_start >= W_in) continue;
        sum += input[h_start * W_in + w_start];
    }

    float max_val = block_reduce_max(sum);
    float mean = block_reduce_sum(sum) / kernel_size;
    float variance = block_reduce_sum((sum - mean) * (sum - mean)) / kernel_size;
    float std_dev = sqrtf(variance + 1e-5);

    float x = (max_val - mean) / std_dev;
    float gelu = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));

    output[batch_idx * C_in + channel_idx] = gelu;
}

torch::Tensor conv_gelu_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size, int stride, int padding, int dilation) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D");

    int M = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int kernel_size_sq = kernel_size * kernel_size;
    int stride_sq = stride * stride;
    int padding_sq = padding * padding;

    int H_out = (H_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int W_out = (W_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    auto output = torch::empty({M, C_in}, input.options());

    int total_elements = M * C_in;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_gelu_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        M, C_in, H_in, W_in,
        kernel_size,
        stride, padding, dilation
    );

    return output;
}

torch::Tensor adaptive_avg_pool2d_cuda(torch::Tensor input, int output_size) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D");
    TORCH_CHECK(output_size == 1, "Only output_size=1 supported");

    int batch_size = input.size(0);
    int channels = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    auto output = torch::empty({batch_size, channels}, input.options());

    int total_elements = batch_size * channels;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    adaptive_avg_pool2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size, channels, H_in, W_in
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_gelu_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size, int stride, int padding, int dilation);
torch::Tensor adaptive_avg_pool2d_cuda(torch::Tensor input, int output_size);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_gelu_cuda', 'adaptive_avg_pool2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return fused_ops.adaptive_avg_pool2d_cuda(
            fused_ops.conv_gelu_cuda(
                x,
                self.conv.weight,
                self.conv.bias,
                self.conv.kernel_size[0],
                self.conv.stride[0],
                self.conv.padding[0],
                self.conv.dilation[0]
            ),
            1
        )