import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused convolution and activation operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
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
    v = (lane_id < num_warps) ? shm[lane_id] : -INFINITY;
    v = warp_reduce_max(v);
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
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
    v = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    v = warp_reduce_sum(v);
    return v;
}

__global__ void fused_activations_kernel(const float* input, float* output, int N, int C, int D, int H, int W, int S) {
    const int n = blockIdx.x / S;
    const int s = blockIdx.x % S;
    const int c = blockIdx.y;
    const int d = threadIdx.x;

    if (n >= N || c >= C || d >= D || s >= S) return;

    const int input_offset = n * C * D * H * W + c * D * H * W + d * H * W;
    float sum = 0.0f;

    for (int h = threadIdx.y; h < H; h += blockDim.y) {
        for (int w = threadIdx.x; w < W; w += blockDim.x) {
            const int input_idx = input_offset + h * W + w;
            sum += input[input_idx];
        }
    }

    const float max_val = block_reduce_max(sum);
    const float sum_val = block_reduce_sum(sum);
    const float mean = sum_val / (W * H);

    float x = (input[input_offset + h * W + w] - max_val) / (mean - max_val);
    float relu = fmaxf(x, 0.0f);
    float leaky_relu = fmaxf(relu, 0.01f * (-relu));
    float gelu = leaky_relu * 0.5f * (1.0f + tanhf(0.7978845608f * (leaky_relu + 0.044715f * leaky_relu * leaky_relu * leaky_relu)));
    float sigmoid = 1.0f / (1.0f + expf(-gelu));
    output[input_offset + h * W + w] = sigmoid + self.bias[c];
}

torch::Tensor fused_activations_cuda(torch::Tensor input, torch::Tensor bias, int S) {
    const int N = input.size(0);
    const int C = input.size(1);
    const int D = input.size(2);
    const int H = input.size(3);
    const int W = input.size(4);

    auto output = torch::empty_like(input);
    const int block_size = 256;
    const int grid_size = N * C * S;

    fused_activations_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, D, H, W, S
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_activations_cuda(torch::Tensor input, torch::Tensor bias, int S);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_activations_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return fused_ops.fused_activations_cuda(x, self.bias, self.conv.groups)