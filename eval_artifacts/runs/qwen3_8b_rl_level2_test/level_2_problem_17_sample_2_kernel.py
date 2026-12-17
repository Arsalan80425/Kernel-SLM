import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused operations in CUDA
source = """
#include <torch/extension.h>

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

    val = (threadIdx.x < (blockDim.x + WARP_SIZE - 1) / WARP_SIZE) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void fused_conv_instnorm_div_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int M, int C, int H, int W, int kernel_size,
    float eps, float divide_by) {

    int channel = blockIdx.x;
    int spatial_idx = blockIdx.y;
    int total_spatial = H * W;

    if (channel >= C || spatial_idx >= total_spatial) return;

    int h = spatial_idx / W;
    int w = spatial_idx % W;

    float sum_x = 0.0f;
    float sum_x2 = 0.0f;

    for (int i = threadIdx.x; i < kernel_size * kernel_size; i += blockDim.x) {
        int dh = h + (i / kernel_size) - (kernel_size / 2);
        int dw = w + (i % kernel_size) - (kernel_size / 2);

        if (0 <= dh && dh < H && 0 <= dw && dw < W) {
            int idx = (channel * H * W + dh * W + dw);
            float val = input[idx];
            sum_x += val;
            sum_x2 += val * val;
        }
    }

    sum_x = block_reduce_sum(sum_x);
    sum_x2 = block_reduce_sum(sum_x2);

    if (threadIdx.x == 0) {
        float mean = sum_x / (kernel_size * kernel_size);
        float var = (sum_x2 - sum_x * mean) / (kernel_size * kernel_size) + eps;
        float inv_std = rsqrtf(var);
        float gamma = (bias != nullptr) ? bias[channel] : 1.0f;
        float beta = (bias != nullptr) ? 0.0f : 0.0f;
        float scale = gamma * inv_std;
        float shift = beta - mean * gamma * inv_std;
        output[channel * total_spatial + spatial_idx] = (scale * (sum_x / (kernel_size * kernel_size)) + shift) / divide_by;
    }
}

torch::Tensor fused_conv_instnorm_div_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, float eps, float divide_by) {

    int M = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int total_spatial = H * W;
    auto output = torch::empty({M, C, H, W}, input.options());

    dim3 block(256);
    dim3 grid((C + block.x - 1) / block.x, total_spatial);

    fused_conv_instnorm_div_kernel<<<grid, block>>>(
        input.contiguous().data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        M, C, H, W,
        kernel_size,
        eps, divide_by
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_instnorm_div_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, float eps, float divide_by);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_instnorm_div_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, divide_by):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.instance_norm = nn.InstanceNorm2d(out_channels)
        self.divide_by = divide_by

    def forward(self, x):
        return fused_ops.fused_conv_instnorm_div_cuda(
            x, self.conv.weight, self.instance_norm.weight,
            self.conv.kernel_size[0], self.instance_norm.eps, self.divide_by
        )