import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cublasLt.h>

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
    v = (lane_id < num_warps) ? shm[lane_id] : -INFINITY;
    v = warp_reduce_max(v);
    return v;
}

__global__ void softmax_kernel(const float* input, float* output, int N, int C, int D, int H, int W) {
    int c = blockIdx.x;
    int n = blockIdx.y;
    int d = blockIdx.z;
    int h = threadIdx.x;
    int w = threadIdx.y;

    if (c >= C || n >= N || d >= D || h >= H || w >= W) return;

    int input_idx = ((n * C + c) * D + d) * H * W + h * W + w;
    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        for (int j = threadIdx.y; j < W; j += blockDim.y) {
            int idx = ((n * C + c) * D + d) * H * W + i * W + j;
            max_val = fmaxf(max_val, input[idx]);
        }
    }
    max_val = block_reduce_max(max_val);

    float sum = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        for (int j = threadIdx.y; j < W; j += blockDim.y) {
            int idx = ((n * C + c) * D + d) * H * W + i * W + j;
            sum += expf(input[idx] - max_val);
        }
    }
    sum = block_reduce_max(sum);

    float inv_sum = 1.0f / sum;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        for (int j = threadIdx.y; j < W; j += blockDim.y) {
            int idx = ((n * C + c) * D + d) * H * W + i * W + j;
            output[idx] = expf(input[idx] - max_val) * inv_sum;
        }
    }
}

torch::Tensor softmax_cuda(torch::Tensor input) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    torch::Tensor output = torch::empty_like(input);
    dim3 grid(N, C, D);
    dim3 block(H, W);
    softmax_kernel<<<grid, block>>>(input.data_ptr<float>(), output.data_ptr<float>(), N, C, D, H, W);
    return output;
}

__global__ void subtract_swish_max_kernel(const float* input, const float* subtract, float* output, int N, int C, int D, int H, int W) {
    int c = blockIdx.x;
    int n = blockIdx.y;
    int d = blockIdx.z;
    int h = threadIdx.x;
    int w = threadIdx.y;

    if (c >= C || n >= N || d >= D || h >= H || w >= W) return;

    int input_idx = ((n * C + c) * D + d) * H * W + h * W + w;
    float val = input[input_idx] - subtract[c];
    val = val * (1.0f / (1.0f + expf(-val)));
    output[input_idx] = val;
}

torch::Tensor subtract_swish_max_cuda(torch::Tensor input, torch::Tensor subtract) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    torch::Tensor output = torch::empty_like(input);
    dim3 grid(N, C, D);
    dim3 block(H, W);
    subtract_swish_max_kernel<<<grid, block>>>(input.data_ptr<float>(), subtract.data_ptr<float>(), output.data_ptr<float>(), N, C, D, H, W);
    return output;
}
"""

cpp_src = """
torch::Tensor softmax_cuda(torch::Tensor input);
torch::Tensor subtract_swish_max_cuda(torch::Tensor input, torch::Tensor subtract);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['softmax_cuda', 'subtract_swish_max_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, pool_kernel_size, pool_stride, pool_padding):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.max_pool = nn.MaxPool3d(kernel_size=pool_kernel_size, stride=pool_stride, padding=pool_padding)
        self.subtract = nn.Parameter(torch.randn(out_channels))  # Assuming subtraction is element-wise across channels

    def forward(self, x):
        x = self.conv_transpose(x)
        x = self.max_pool(x)
        x = fused_ops.softmax_cuda(x)
        x = fused_ops.subtract_swish_max_cuda(x, self.subtract)
        return x