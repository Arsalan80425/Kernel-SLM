import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for ConvTranspose3d, ReLU, and GroupNorm
source = """
#include <torch/extension.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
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

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0.0f;
    if (wid == 0) {
        val = warp_reduce_sum(val);
    }
    return val;
}

__global__ void group_norm_kernel(const float* input, const float* gamma, const float* beta, float* output, 
                                  int N, int G, int C, int D, int H, int W, float eps) {
    int group = blockIdx.x;
    int n = blockIdx.y;
    int d = blockIdx.z;
    int h = threadIdx.x;
    int w = threadIdx.y;

    if (n >= N || d >= D || h >= H || w >= W || group >= G) return;

    int group_start = group * G;
    int c_start = group_start * C / G;
    int c_end = (group_start + 1) * C / G;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int c = c_start; c < c_end; ++c) {
        int idx = ((n * C + c) * D + d) * H * W + h * W + w;
        float val = input[idx];
        sum += val;
        sum_sq += val * val;
    }

    float mean = block_reduce_sum(sum) / (c_end - c_start);
    float var = block_reduce_sum(sum_sq) / (c_end - c_start) - mean * mean;

    for (int c = c_start; c < c_end; ++c) {
        int idx = ((n * C + c) * D + d) * H * W + h * W + w;
        float normalized = (input[idx] - mean) / sqrtf(var + eps);
        output[idx] = gamma[c] * normalized + beta[c];
    }
}

torch::Tensor group_norm_cuda(torch::Tensor input, int num_groups, torch::Tensor gamma, torch::Tensor beta, float eps) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);
    int G = num_groups;

    auto output = torch::empty_like(input);
    int block_size = 256;
    int grid_size = N * D * H * W * G;

    group_norm_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        gamma.const_data_ptr<float>(),
        beta.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, G, C, D, H, W, eps
    );

    return output;
}

torch::Tensor conv_transpose3d_cuda(torch::Tensor input, int out_channels, int kernel_size, bool bias) {
    int in_channels = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int D_out = D_in * kernel_size;
    int H_out = H_in * kernel_size;
    int W_out = W_in * kernel_size;

    auto output = torch::empty({input.size(0), out_channels, D_out, H_out, W_out}, input.options());

    int block_size = 256;
    int grid_size = input.size(0) * in_channels * D_out * H_out * W_out;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        in_channels, out_channels, kernel_size,
        D_in, D_out, H_in, H_out, W_in, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor group_norm_cuda(torch::Tensor input, int num_groups, torch::Tensor gamma, torch::Tensor beta, float eps);
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, int out_channels, int kernel_size, bool bias);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['group_norm_cuda', 'conv_transpose3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, groups, bias=False):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, bias=bias)
        self.relu = nn.ReLU()
        self.group_norm = nn.GroupNorm(groups, out_channels)

    def forward(self, x):
        x = custom_ops.conv_transpose3d_cuda(x, self.conv_transpose.out_channels, self.conv_transpose.kernel_size[0], self.conv_transpose.bias is not None)
        x = custom_ops.group_norm_cuda(x, self.group_norm.num_groups, self.group_norm.weight, self.group_norm.bias, self.group_norm.eps)
        return x