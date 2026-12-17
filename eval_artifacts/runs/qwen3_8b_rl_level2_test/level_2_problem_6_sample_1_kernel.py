```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused softmax and max pooling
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
    static __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    v = warp_reduce_max(v);

    if (lane == 0) {
        shared[wid] = v;
    }
    __syncthreads();

    v = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : -INFINITY;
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
    static __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    v = warp_reduce_sum(v);

    if (lane == 0) {
        shared[wid] = v;
    }
    __syncthreads();

    v = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0.0f;
    v = warp_reduce_sum(v);

    return v;
}

__global__ void fused_softmax_maxpool3d_kernel(
    const float* input, float* output,
    int batch_size, int channels,
    int D, int H, int W,
    int kernel_size
) {
    int batch = blockIdx.x / channels;
    int channel = blockIdx.x % channels;

    int spatial_elements = D * H * W;
    int threads_per_block = 256;
    int blocks_per_spatial = (spatial_elements + threads_per_block - 1) / threads_per_block;

    __shared__ float max_val;
    __shared__ float sum_val;

    // Phase 1: Compute max
    max_val = -INFINITY;
    for (int idx = threadIdx.x; idx < spatial_elements; idx += threads_per_block) {
        int d = idx / (H * W);
        int h = (idx % (H * W)) / W;
        int w = idx % W;
        int spatial_idx = d * H * W + h * W + w;
        int input_idx = batch * channels * D * H * W + channel * D * H * W + spatial_idx;
        max_val = fmaxf(max_val, input[input_idx]);
    }

    max_val = block_reduce_max(max_val);

    if (threadIdx.x == 0) {
        sum_val = 0.0f;
        for (int idx = threadIdx.x; idx < spatial_elements; idx += threads_per_block) {
            int d = idx / (H * W);
            int h = (idx % (H * W)) / W;
            int w = idx % W;
            int spatial_idx = d * H * W + h * W + w;
            int input_idx = batch * channels * D * H * W + channel * D * H * W + spatial_idx;
            sum_val += expf(input[input_idx] - max_val);
        }
        sum_val = block_reduce_sum(sum_val);
        output[batch * channels * D * H * W + channel * D * H * W] = sum_val;
    }
}

torch::Tensor fused_softmax_maxpool3d_cuda(
    torch::Tensor input, int kernel_size
) {
    int batch_size = input.size(0);
    int channels = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    torch::Tensor output = torch::empty({batch_size, channels, D, H, W}, input.options());

    int total_blocks = batch_size * channels;
    int threads_per_block = 256;
    int blocks_per_spatial = (D * H * W + threads_per_block - 1) / threads_per_block;

    fused_softmax_maxpool3d_kernel<<<total_blocks, threads_per_block>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size, channels,
        D, H, W,
        kernel_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_softmax_maxpool3d_cuda(torch::Tensor input, int kernel_size);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_softmax_maxpool3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, pool_kernel_size):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.pool1 = nn.MaxPool3d(pool_kernel_size)
        self.pool2 = nn.MaxPool3d(pool_kernel_size)

    def forward(self, x):
        x = self.conv(x)
        x = fused_ops.fused_softmax_maxpool3d_cuda(x, self.pool1.kernel_size[0])
        x = fused_ops.fused_softmax_maxpool3d_cuda(x, self.pool1.kernel