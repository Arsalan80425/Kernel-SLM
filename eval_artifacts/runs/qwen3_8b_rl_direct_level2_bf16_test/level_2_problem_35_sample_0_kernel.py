import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + HardSwish + MaxPool + Mish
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
    int output_h, int output_w,
    float subtract_value
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * output_h * output_w) return;

    int n = idx / (C * output_h * output_w);
    int remainder = idx % (C * output_h * output_w);
    int c = remainder / (output_h * output_w);
    remainder %= (output_h * output_w);
    int oh = remainder / output_w;
    int ow = remainder % output_w;

    int start_h = oh * stride_h - padding_h;
    int start_w = ow * stride_w - padding_w;

    float max_val = -INFINITY;
    for (int h = 0; h < kernel_h; ++h) {
        int input_h = start_h + h;
        if (input_h < 0 || input_h >= H) continue;
        for (int w = 0; w < kernel_w; ++w) {
            int input_w = start_w + w;
            if (input_w < 0 || input_w >= W) continue;
            int input_idx = n * C * H * W + c * H * W + input_h * W + input_w;
            float val = input[input_idx];
            max_val = fmaxf(max_val, val);
        }
    }

    float max_val_block = block_reduce_max(max_val);
    if (threadIdx.x % WARP_SIZE == 0) {
        max_val = max_val_block;
    }
    __syncthreads();

    float sum = 0.0f;
    for (int h = 0; h < kernel_h; ++h) {
        int input_h = start_h + h;
        if (input_h < 0 || input_h >= H) continue;
        for (int w = 0; w < kernel_w; ++w) {
            int input_w = start_w + w;
            if (input_w < 0 || input_w >= W) continue;
            int input_idx = n * C * H * W + c * H * W + input_h * W + input_w;
            sum += input[input_idx];
        }
    }

    float sum_block = block_reduce_sum(sum);
    if (threadIdx.x % WARP_SIZE == 0) {
        sum = sum_block;
    }
    __syncthreads();

    float mean = sum / (kernel_h * kernel_w);
    float hardswish = max_val * (1.0f + (max_val - 3.0f) * 0.16666667f) * 0.5f;
    hardswish = fmaxf(0.0f, fminf(hardswish, 6.0f));
    hardswish -= subtract_value;

    float x = hardswish;
    float mish = x * tanhf(softplus(x));
    output[idx] = mish;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_h,
    int output_w,
    float subtract_value
) {
    auto output = torch::empty({input.size(0), input.size(1), output_h, output_w}, input.options());
    int num_elements = output.numel();
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input.size(0),
        input.size(1),
        input.size(2),
        input.size(3),
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        output_h,
        output_w,
        subtract_value
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w, int output_h, int output_w, float subtract_value);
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
    def __init__(self, in_channels, out_channels, kernel_size, subtract_value, pool_kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.subtract_value = subtract_value
        self.pool = nn.MaxPool2d(pool_kernel_size)

    def forward(self, x):
        kernel_h = self.conv.kernel_size[0]
        kernel_w = self.conv.kernel_size[1]
        stride_h = self.conv.stride[0]
        stride_w = self.conv.stride[1]
        padding_h = self.conv.padding[0]
        padding_w = self.conv.padding[1]
        output_h = self.pool.output_size[0]
        output_w = self.pool.output_size[1]
        return fused_ops.fused_ops_cuda(x, kernel_h, kernel_w, stride_h, stride_w, padding_h, padding_w, output_h, output_w, self.subtract_value)