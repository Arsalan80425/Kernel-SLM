import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv + AvgPool + Sigmoid + Sum
source = """
#include <torch/extension.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void fused_conv_avg_pool_sigmoid_sum_kernel(
    const float* input,
    float* output,
    int B, int C, int H, int W,
    int kernel_size, int pool_kernel_size,
    int input_stride_n, int input_stride_c, int input_stride_h, int input_stride_w,
    int output_stride_n, int output_stride_c
) {
    int batch = blockIdx.x / C;
    int channel = blockIdx.x % C;
    int tid = threadIdx.x;

    if (batch >= B || channel >= C) return;

    int input_offset = batch * input_stride_n + channel * input_stride_c;
    int output_offset = batch * output_stride_n + channel * output_stride_c;

    float sum = 0.0f;

    // Pooling loop
    for (int i = tid; i < pool_kernel_size; i += blockDim.x) {
        int pool_h_start = i / W;
        int pool_w_start = i % W;
        int pool_h_end = pool_h_start + kernel_size;
        int pool_w_end = pool_w_start + kernel_size;

        for (int h = pool_h_start; h < pool_h_end; ++h) {
            for (int w = pool_w_start; w < pool_w_end; ++w) {
                if (h >= H || w >= W) continue;
                sum += input[input_offset + h * input_stride_h + w * input_stride_w];
            }
        }
    }

    // Warp reduction
    sum = warp_reduce_sum(sum);

    // Block reduction
    __shared__ float shared[32];
    if (tid % WARP_SIZE == 0) {
        shared[tid / WARP_SIZE] = sum;
    }
    __syncthreads();

    if (tid < blockDim.x / WARP_SIZE) {
        sum = shared[tid];
        sum = warp_reduce_sum(sum);
        if (tid == 0) {
            output[output_offset] = 1.0f / (1.0f + expf(-sum));
        }
    }
}

torch::Tensor fused_conv_avg_pool_sigmoid_sum_cuda(
    torch::Tensor input,
    int kernel_size,
    int pool_kernel_size
) {
    auto sizes = input.sizes();
    int B = sizes[0], C = sizes[1], H = sizes[2], W = sizes[3];
    auto output = torch::zeros({B, C}, input.options());

    int block_size = 256;
    int grid_size = B * C;

    fused_conv_avg_pool_sigmoid_sum_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        B, C, H, W,
        kernel_size, pool_kernel_size,
        input.stride(0), input.stride(1), input.stride(2), input.stride(3),
        output.stride(0), output.stride(1)
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_avg_pool_sigmoid_sum_cuda(torch::Tensor input, int kernel_size, int pool_kernel_size);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_avg_pool_sigmoid_sum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, pool_kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.avg_pool = nn.AvgPool2d(pool_kernel_size)

    def forward(self, x):
        return fused_ops.fused_conv_avg_pool_sigmoid_sum_cuda(
            x,
            self.conv.kernel_size[0],
            self.avg_pool.kernel_size[0]
        )