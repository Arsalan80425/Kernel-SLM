import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused conv + div + leaky_relu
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
    v = (lane_id < num_warps) ? shm[lane_id] : -INFINITY;
    return warp_reduce_max(v);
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
    v = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    return warp_reduce_sum(v);
}

__global__ void fused_kernel(const float* input, int input_stride_h, int input_stride_w, float* output, float divisor, int output_h, int output_w) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= output_h * output_w) return;

    const int h = idx / output_w;
    const int w = idx % output_w;

    float sum = 0.0f;
    for (int i = 0; i < 3; ++i) {
        const int input_h = h + i;
        const int input_w = w + i;
        if (input_h < input_stride_h && input_w < input_stride_w) {
            sum += input[input_h * input_stride_w + input_w];
        }
    }

    const float avg = sum / divisor;
    output[idx] = avg > 0.0f ? avg : 0.01f * avg;
}

torch::Tensor fused_op(torch::Tensor input, int divisor) {
    const int input_h = input.size(2);
    const int input_w = input.size(3);
    const int output_h = input_h - 2;
    const int output_w = input_w - 2;

    auto output = torch::empty({input.size(0), input.size(1), output_h, output_w}, input.options());
    const int num_elements = output.numel();
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;

    fused_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        input.stride(2),
        input.stride(3),
        output.mutable_data_ptr<float>(),
        divisor,
        output_h,
        output_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_op(torch::Tensor input, int divisor);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_op'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, divisor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.divisor = divisor

    def forward(self, x):
        return fused_ops.fused_op(x, self.divisor)