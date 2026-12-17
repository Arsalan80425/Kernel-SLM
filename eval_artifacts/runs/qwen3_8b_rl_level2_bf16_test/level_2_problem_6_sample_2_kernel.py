```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused 3D convolution, softmax, and max pooling
source = """
#include <torch/extension.h>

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
    v = warp_reduce_max((lane_id < num_warps) ? shm[lane_id] : -INFINITY);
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
    v = warp_reduce_sum((lane_id < num_warps) ? shm[lane_id] : 0.0f);
    return v;
}

__global__ void fused_conv_softmax_pool3d_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int input_batch,
    int input_channels,
    int input_depth,
    int input_height,
    int input_width,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int pool_kernel_d, int pool_kernel_h, int pool_kernel_w,
    int pool_stride_d, int pool_stride_h, int pool_stride_w,
    int output_channels,
    int output_depth, int output_height, int output_width
) {
    int n = blockIdx.x;
    if (n >= input_batch) return;

    int c_out = blockIdx.y;
    if (c_out >= output_channels) return;

    int d_out = blockIdx.z;
    int h_out = threadIdx.x;
    int w_out = threadIdx.y;

    if (d_out >= output_depth || h_out >= output_height || w_out >= output_width) return;

    int d_start = d_out * pool_stride_d;
    int h_start = h_out * pool_stride_h;
    int w_start = w_out * pool_stride_w;

    int d_end = d_start + pool_kernel_d;
    int h_end = h_start + pool_kernel_h;
    int w_end = w_start + pool_kernel_w;

    float max_val = -INFINITY;
    float sum_exp = 0.0f;

    for (int d_in = d_start; d_in < d_end; d_in += blockDim.x) {
        for (int h_in = h_start; h_in < h_end; h_in += blockDim.y) {
            for (int w_in = w_start; w_in < w_end; w_in += blockDim.z) {
                int input_idx = n * input_channels * input_depth * input_height * input_width +
                                c_out * input_depth * input_height * input_width +
                                d_in * input_height * input_width +
                                h_in * input_width +
                                w_in;
                float val = input[input_idx];
                max_val = fmaxf(max_val, val);
                sum_exp += expf(val - max_val);
            }
        }
    }

    max_val = block_reduce_max(max_val);
    sum_exp = block_reduce_sum(sum_exp);

    int output_idx = n * output_channels * output_depth * output_height * output_width +
                     c_out * output_depth * output_height * output_width +
                     d_out * output_height * output_width +
                     h_out * output_width +
                     w_out;

    output[output_idx] = (sum_exp > 0) ? (expf(max_val) / sum_exp) : 0.0f;
}

torch::Tensor fused_conv_softmax_pool3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int pool_kernel_d, int pool_kernel_h, int pool_kernel_w,
    int pool_stride_d, int pool_stride_h, int pool_stride_w
) {
    int input_batch = input.size(0);
    int input_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_channels = weight.size(0);
    int output_depth = (input_depth - kernel_d) / stride_d + 1;
    int output_height = (input_height - kernel_h) / stride_h + 1;
    int output_width = (input_width - kernel_w) / stride_w + 1;

    auto output = torch::empty({input_batch, output_channels, output_depth, output_height, output_width}, input.options());

    dim3 grid(input_batch, output_channels, output_depth);
    dim3 block(32, 16, 1);

    fused_conv_softmax_pool3d_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input_batch,
        input_channels,
        input_depth,
        input_height,
        input_width,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        pool_kernel_d, pool_kernel_h, pool_kernel_w,
        pool_stride_d, pool_stride_h, pool_stride_w,
        output_channels,
        output_depth, output_height, output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_softmax_pool3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int pool_kernel_d, int pool_kernel_h, int pool_kernel_w,
    int pool_stride_d, int pool_stride_h, int pool_stride_w
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_softmax_pool3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, pool_kernel_size):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.pool1 = nn.MaxPool3d(pool_kernel_size)
        self.pool2 = nn.MaxPool3d(pool_kernel_size)

    def forward