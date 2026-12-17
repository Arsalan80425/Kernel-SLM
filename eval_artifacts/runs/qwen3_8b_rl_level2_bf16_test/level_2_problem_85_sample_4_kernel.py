import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused conv + groupnorm + scaling + maxpool + clamp
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, mask));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_max(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_max(val);
    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : -INFINITY;
    if (wid == 0) {
        val = warp_reduce_max(val);
    }
    return val;
}

__global__ void conv_group_norm_scale_maxpool_clamp_kernel(
    const float* input,
    float* output,
    const float* scale,
    const int in_channels,
    const int out_channels,
    const int kernel_size,
    const int num_groups,
    const int maxpool_kernel_size,
    const float clamp_min,
    const float clamp_max,
    const int batch_size,
    const int H,
    const int W,
    const int C,
    const int H_out,
    const int W_out
) {
    int spatial_idx = blockIdx.x;
    int batch_idx = spatial_idx / (H_out * W_out);
    int h_out = (spatial_idx % (H_out * W_out)) / W_out;
    int w_out = spatial_idx % W_out;

    int b = batch_idx;
    int h = h_out * maxpool_kernel_size;
    int w = w_out * maxpool_kernel_size;

    float max_val = -INFINITY;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        for (int kh = 0; kh < kernel_size; ++kh) {
            for (int kw = 0; kw < kernel_size; ++kw) {
                int in_h = h + kh;
                int in_w = w + kw;
                if (in_h < H && in_w < W) {
                    int input_idx = b * C * H * W + c * H * W + in_h * W + in_w;
                    max_val = fmaxf(max_val, input[input_idx]);
                }
            }
        }
    }

    float max_val_block = block_reduce_max(max_val);
    float inv_std = 1.0f / sqrtf(max_val_block);

    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float mean = max_val_block * inv_std;
        float inv_std_c = inv_std / mean;
        float scale_val = scale[c];
        output[spatial_idx * C + c] = fmaxf(fminf((input[spatial_idx * C + c] - mean) * inv_std_c * scale_val, clamp_max), clamp_min);
    }
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor scale,
    int in_channels,
    int out_channels,
    int kernel_size,
    int num_groups,
    int maxpool_kernel_size,
    float clamp_min,
    float clamp_max
) {
    int B = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int H_out = H / maxpool_kernel_size;
    int W_out = W / maxpool_kernel_size;

    auto output = torch::empty({B, out_channels, H_out, W_out}, input.options());

    int total_spatial = H_out * W_out;
    int block_size = 256;
    int threads_per_block = 256;

    dim3 grid(total_spatial);
    dim3 block(threads_per_block);

    conv_group_norm_scale_maxpool_clamp_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        scale.const_data_ptr<float>(),
        in_channels,
        out_channels,
        kernel_size,
        num_groups,
        maxpool_kernel_size,
        clamp_min,
        clamp_max,
        B,
        H,
        W,
        C,
        H_out,
        W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor scale, int in_channels, int out_channels, int kernel_size, int num_groups, int maxpool_kernel_size, float clamp_min, float clamp_max);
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
    def __init__(self, in_channels, out_channels, kernel_size, num_groups, scale_shape, maxpool_kernel_size, clamp_min, clamp_max):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.group_norm = nn.GroupNorm(num_groups, out_channels)
        self.scale = nn.Parameter(torch.ones(*scale_shape))
        self.maxpool = nn.MaxPool2d(kernel_size=maxpool_kernel_size)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.scale,
            self.conv.in_channels,
            self.conv.out_channels,
            self.conv.kernel_size[0],
            self.group_norm.num_groups,
            self.maxpool.kernel_size[0],
            self.clamp_min,
            self.clamp_max
        )