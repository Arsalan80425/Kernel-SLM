import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear + group norm + leaky_relu + add
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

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

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void fused_gn_leaky_relu_add_kernel(
    const float* input,
    const float* gamma,
    const float* beta,
    float* output,
    float eps,
    float negative_slope,
    int batch_size,
    int num_channels,
    int channels_per_group,
    int num_groups
) {
    int group_idx = blockIdx.x / batch_size;
    int batch_idx = blockIdx.x % batch_size;
    int channel_start = group_idx * channels_per_group;
    int elements_per_group = channels_per_group;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < elements_per_group; i += blockDim.x) {
        int channel = channel_start + i;
        int idx = batch_idx * num_channels + channel;
        sum += input[idx];
    }
    sum = block_reduce_sum(sum);

    float mean = sum / elements_per_group;
    float var = 0.0f;
    for (int i = threadIdx.x; i < elements_per_group; i += blockDim.x) {
        int channel = channel_start + i;
        int idx = batch_idx * num_channels + channel;
        float x = input[idx] - mean;
        var += x * x;
    }
    var = block_reduce_sum(var) / elements_per_group;
    float inv_std = rsqrtf(var + eps);

    for (int i = threadIdx.x; i < elements_per_group; i += blockDim.x) {
        int channel = channel_start + i;
        int idx = batch_idx * num_channels + channel;
        float x = (input[idx] - mean) * inv_std;
        x = x * gamma[channel] + beta[channel];
        x = fmaxf(x, 0.0f) + x * negative_slope;
        x += x;
        output[idx] = x;
    }
}

torch::Tensor fused_gn_leaky_relu_add_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    float eps,
    float negative_slope
) {
    int batch_size = input.size(0);
    int num_channels = input.size(1);
    int channels_per_group = num_channels / gamma.size(0);
    int num_groups = gamma.size(0);

    torch::Tensor output = torch::empty_like(input);
    int grid_size = batch_size * num_groups;
    int block_size = 256;

    fused_gn_leaky_relu_add_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        output.data_ptr<float>(),
        eps,
        negative_slope,
        batch_size,
        num_channels,
        channels_per_group,
        num_groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gn_leaky_relu_add_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    float eps,
    float negative_slope
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gn_leaky_relu_add_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_groups, eps=1e-5, negative_slope=0.01):
        super().__init__()
        self.fc = nn.Linear(input_size, hidden_size)
        self.gn = nn.GroupNorm(num_groups=num_groups, num_channels=hidden_size, eps=eps)
        self.leaky_relu = nn.LeakyReLU(negative_slope=negative_slope)

    def forward(self, x):
        return fused_ops.fused_gn_leaky_relu_add_cuda(
            self.fc(x),
            self.gn.weight,
            self.gn.bias,
            self.gn.eps,
            self.leaky_relu.negative_slope
        )