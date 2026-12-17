import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused activation and batch norm CUDA kernel
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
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

__global__ void fused_activation_bn_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    const float* running_mean,
    const float* running_var,
    float eps,
    float* output,
    int N,
    int C,
    int H,
    int W,
    int S
) {
    const int c = blockIdx.x;
    const int n = blockIdx.y;
    const int h = blockIdx.z;

    const int input_offset = n * C * H * W + c * H * W + h * S;
    const int output_offset = n * C * H * W + c * H * W + h * S;

    float max_val = -INFINITY;
    float sum_val = 0.0f;

    for (int i = threadIdx.x; i < S; i += blockDim.x) {
        const int input_idx = input_offset + i;
        const float val = input[input_idx];
        max_val = fmaxf(max_val, val);
        sum_val += val;
    }

    max_val = block_reduce_max(max_val);
    sum_val = block_reduce_sum(sum_val);

    const float mean = sum_val / S;
    const float var = (block_reduce_sum((input[input_idx] - mean) * (input[input_idx] - mean)) / S) + eps;

    const float inv_std = rsqrtf(var);

    for (int i = threadIdx.x; i < S; i += blockDim.x) {
        const int input_idx = input_offset + i;
        const float val = input[input_idx];
        const float normalized = (val - mean) * inv_std;
        const float activated = tanhf(softplus(normalized));
        output[output_offset + i] = activated * weight[c] + bias[c];
    }
}

torch::Tensor fused_activation_bn_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float eps
) {
    const int N = input.size(0);
    const int C = input.size(1);
    const int H = input.size(2);
    const int W = input.size(3);
    const int S = input.stride(3);

    auto output = torch::empty_like(input);

    const dim3 grid(N, C, H);
    const dim3 block(256);

    fused_activation_bn_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        running_mean.const_data_ptr<float>(),
        running_var.const_data_ptr<float>(),
        eps,
        output.mutable_data_ptr<float>(),
        N, C, H, W, S
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_activation_bn_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor running_mean, torch::Tensor running_var, float eps);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_activation_bn_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, eps=1e-5, momentum=0.1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bn = nn.BatchNorm2d(out_channels, eps=eps, momentum=momentum)

    def forward(self, x):
        return fused_ops.fused_activation_bn_cuda(
            x,
            self.bn.weight,
            self.bn.bias,
            self.bn.running_mean,
            self.bn.running_var,
            self.bn.eps
        )