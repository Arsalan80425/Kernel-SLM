import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for fused operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_sum(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < (blockDim.x / WARP_SIZE)) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void fused_conv_add_scale_sigmoid_groupnorm_kernel(
    const float* input, const float* weight, const float* bias, const float* scale,
    float* output, int C, int H, int W, int kernel_size, int stride, int padding, int num_groups, int N, float eps) {
    
    int group_idx = blockIdx.x;
    int n = group_idx / num_groups;
    int g = group_idx % num_groups;

    int c_start = g * C / num_groups;
    int c_end = (g + 1) * C / num_groups;

    int threads_per_block = 256;
    int elements_per_group = (c_end - c_start) * H * W;
    int blocks = (elements_per_group + threads_per_block - 1) / threads_per_block;

    float sum_x = 0.0f;
    float sum_x2 = 0.0f;

    for (int i = threadIdx.x; i < elements_per_group; i += threads_per_block) {
        int c = c_start + (i / (H * W));
        int h = (i / W) % H;
        int w = i % W;

        int input_idx = n * C * H * W + c * H * W + h * W + w;
        float val = input[input_idx] + bias[c] * scale[c];

        sum_x += val;
        sum_x2 += val * val;
    }

    sum_x = block_reduce_sum(sum_x);
    sum_x2 = block_reduce_sum(sum_x2);

    if (threadIdx.x == 0) {
        float mean = sum_x / elements_per_group;
        float var = (sum_x2 / elements_per_group) - (mean * mean);
        float inv_std = rsqrtf(var + eps);
        output[n * C * H * W + c_start * H * W + h * W + w] = (val - mean) * inv_std;
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor scale, 
                            int kernel_size, int stride, int padding, int num_groups, float eps) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    auto output = torch::empty_like(input);
    int elements_per_group = C / num_groups * H * W;

    int grid_size = N * num_groups;
    int block_size = 256;

    fused_conv_add_scale_sigmoid_groupnorm_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        scale.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        C,
        H,
        W,
        kernel_size,
        stride,
        padding,
        num_groups,
        N,
        eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor scale, 
                            int kernel_size, int stride, int padding, int num_groups, float eps);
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
    def __init__(self, in_channels, out_channels, kernel_size, num_groups, bias_shape, scale_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scale = nn.Parameter(torch.randn(scale_shape))
        self.group_norm = nn.GroupNorm(num_groups, out_channels)

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.conv.weight,
            self.bias,
            self.scale,
            self.conv.kernel_size[0],
            self.conv.stride[0],
            self.conv.padding[0],
            self.group_norm.num_groups,
            self.group_norm.eps
        )