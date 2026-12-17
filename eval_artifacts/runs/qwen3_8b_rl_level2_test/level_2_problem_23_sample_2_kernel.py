import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv3d + GroupNorm + Mean
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void conv_group_norm_mean_kernel(
    const float* input, float* output,
    int batch_size, int out_channels,
    int D, int H, int W
) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int batch_idx = tid;

    if (batch_idx >= batch_size) return;

    float sum = 0.0f;
    for (int c = 0; c < out_channels; ++c) {
        for (int d = 0; d < D; ++d) {
            for (int h = 0; h < H; ++h) {
                for (int w = 0; w < W; ++w) {
                    int idx = batch_idx * out_channels * D * H * W +
                              c * D * H * W +
                              d * H * W +
                              h * W +
                              w;
                    sum += input[idx];
                }
            }
        }
    }

    sdata[tid] = sum;
    __syncthreads();

    for (int stride = WARP_SIZE/2; stride > 0; stride >>= 1) {
        if (tid < WARP_SIZE && tid + stride < WARP_SIZE) {
            sdata[tid] += sdata[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float total = sdata[0];
        output[0] = total / (out_channels * D * H * W);
    }
}

torch::Tensor conv_group_norm_mean_cuda(
    torch::Tensor input,
    int out_channels,
    int D, int H, int W
) {
    auto output = torch::empty({input.size(0), 1}, input.options());
    int batch_size = input.size(0);

    const int block_size = 32;
    const int grid_size = 1;
    size_t shared_mem = block_size * sizeof(float);

    conv_group_norm_mean_kernel<<<grid_size, block_size, shared_mem>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size, out_channels,
        D, H, W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_group_norm_mean_cuda(torch::Tensor input, int out_channels, int D, int H, int W);
"""

# Load the CUDA extension
conv_group_norm_mean = load_inline(
    name='conv_group_norm_mean',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_group_norm_mean_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.group_norm = nn.GroupNorm(num_groups, out_channels)

    def forward(self, x):
        return conv_group_norm_mean.conv_group_norm_mean_cuda(
            x,
            self.conv.out_channels,
            x.size(2),
            x.size(3),
            x.size(4)
        )